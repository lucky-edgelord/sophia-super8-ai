//! Reader for the exporter's "OMQ1" weight files: a JSON index followed by raw tensor data.
use std::collections::HashMap;

/// int8 weights, n x k, in panels of 4 rows: for each panel and each 32-wide block along k,
/// 4 x 32 weight bytes. The 4 rows' scales and offset corrections sit in their own interleaved arrays,
/// so one vector load fetches all four. The weight bytes stay inside the loaded file (repacked in place).
pub struct Q8 {
    pub n: usize,
    pub k: usize,
    pub p: &'static [i8], // [n/4][k/32][4][32]
    pub ps: Vec<f32>,     // [n/4][k/32][4] scales
    pub pc: Vec<i32>,     // [n/4][k/32][4] -64 * sum of the block's weights (undoes the +64 activation offset)
}

impl Q8 {
    /// Repack row-major int8 weights into panels, in place.
    pub fn from_rows(n: usize, k: usize, q: &'static mut [i8], s: &[f32]) -> Q8 {
        assert!(n % 4 == 0 && k % 32 == 0);
        let nb = k / 32;
        let mut ps = vec![0f32; n * nb];
        let mut pc = vec![0i32; n * nb];
        let mut tmp = vec![0i8; 4 * k];
        for g in 0..n / 4 {
            let grp = &mut q[g * 4 * k..(g + 1) * 4 * k];
            tmp.copy_from_slice(grp);
            for i in 0..4 {
                let r = g * 4 + i;
                for b in 0..nb {
                    let src = &tmp[i * k + b * 32..i * k + b * 32 + 32];
                    let dst = (b * 4 + i) * 32;
                    grp[dst..dst + 32].copy_from_slice(src);
                    ps[(g * nb + b) * 4 + i] = s[r * nb + b];
                    pc[(g * nb + b) * 4 + i] = -64 * src.iter().map(|&v| v as i32).sum::<i32>();
                }
            }
        }
        Q8 { n, k, p: q, ps, pc }
    }
}

pub struct Store {
    data: &'static mut [u8], // leaked: int8 weights are used in place for the life of the program
    index: HashMap<String, (String, Vec<usize>, usize, usize)>,
}

fn f16_to_f32(h: u16) -> f32 {
    let s = ((h >> 15) as u32) << 31;
    let e = ((h >> 10) & 0x1f) as u32;
    let m = (h & 0x3ff) as u32;
    let bits = if e == 0 {
        if m == 0 { s } else {
            // subnormal
            let mut e2 = 127 - 15 + 1;
            let mut m2 = m;
            while m2 & 0x400 == 0 { m2 <<= 1; e2 -= 1; }
            s | ((e2 as u32) << 23) | ((m2 & 0x3ff) << 13)
        }
    } else if e == 31 { s | 0x7f80_0000 | (m << 13) } else { s | ((e + 127 - 15) << 23) | (m << 13) };
    f32::from_bits(bits)
}

/// Minimal parser for the flat JSON index: {"name": ["dtype", [d0, d1], offset, nbytes], ...}
fn parse_index(h: &str) -> HashMap<String, (String, Vec<usize>, usize, usize)> {
    let b = h.as_bytes();
    let mut i = 0;
    let mut out = HashMap::new();
    let read_str = |i: &mut usize| -> String {
        while b[*i] != b'"' { *i += 1; }
        *i += 1;
        let s = *i;
        while b[*i] != b'"' { *i += 1; }
        let r = h[s..*i].to_string();
        *i += 1;
        r
    };
    let read_num = |i: &mut usize| -> usize {
        while !b[*i].is_ascii_digit() { *i += 1; }
        let mut v = 0usize;
        while b[*i].is_ascii_digit() { v = v * 10 + (b[*i] - b'0') as usize; *i += 1; }
        v
    };
    loop {
        while i < b.len() && b[i] != b'"' && b[i] != b'}' { i += 1; }
        if i >= b.len() || b[i] == b'}' { break; }
        let name = read_str(&mut i);
        let dtype = read_str(&mut i);
        while b[i] != b'[' { i += 1; }
        i += 1;
        let mut shape = vec![];
        loop {
            while b[i] == b' ' || b[i] == b',' { i += 1; }
            if b[i] == b']' { i += 1; break; }
            shape.push(read_num(&mut i));
        }
        let off = read_num(&mut i);
        let nb = read_num(&mut i);
        while b[i] != b']' { i += 1; }
        i += 1;
        out.insert(name, (dtype, shape, off, nb));
    }
    out
}

impl Store {
    pub fn new(data: Vec<u8>) -> Result<Store, String> {
        if data.len() < 8 || &data[0..4] != b"OMQ1" { return Err("not an OMQ1 file".into()); }
        let hl = u32::from_le_bytes(data[4..8].try_into().unwrap()) as usize;
        let h = std::str::from_utf8(&data[8..8 + hl]).map_err(|_| "bad header")?;
        let mut index = parse_index(h);
        for v in index.values_mut() { v.2 += 8 + hl; }
        Ok(Store { data: data.leak(), index })
    }

    fn get(&self, name: &str) -> &(String, Vec<usize>, usize, usize) {
        self.index.get(name).unwrap_or_else(|| panic!("missing tensor {name}"))
    }

    pub fn shape(&self, name: &str) -> Vec<usize> { self.get(name).1.clone() }

    pub fn f32(&self, name: &str) -> Vec<f32> {
        let (dt, _, off, nb) = self.get(name);
        let raw = &self.data[*off..*off + *nb];
        match dt.as_str() {
            "f32" => raw.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect(),
            "f16" => raw.chunks_exact(2).map(|c| f16_to_f32(u16::from_le_bytes(c.try_into().unwrap()))).collect(),
            d => panic!("{name}: dtype {d} is not float"),
        }
    }

    pub fn q8(&self, name: &str) -> Q8 {
        let (_, shape, off, nb) = self.get(&format!("{name}.q"));
        // each tensor is a disjoint region of the leaked file, handed out once
        let q: &'static mut [i8] = unsafe { core::slice::from_raw_parts_mut(self.data.as_ptr().add(*off) as *mut i8, *nb) };
        Q8::from_rows(shape[0], shape[1], q, &self.f32(&format!("{name}.s")))
    }
}
