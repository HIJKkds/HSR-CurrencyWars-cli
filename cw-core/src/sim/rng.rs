//! Fast deterministic PRNG (Xoshiro256++ seeded via SplitMix64) for high-throughput simulation.

#[derive(Clone, Debug)]
pub struct FastRng {
    s: [u64; 4],
}

impl FastRng {
    pub fn seed_from_u64(mut seed: u64) -> Self {
        let mut splitmix = || -> u64 {
            seed = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = seed;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^ (z >> 31)
        };
        Self {
            s: [splitmix(), splitmix(), splitmix(), splitmix()],
        }
    }

    #[inline(always)]
    pub fn next_u64(&mut self) -> u64 {
        let result = self.s[0]
            .wrapping_add(self.s[3])
            .rotate_left(23)
            .wrapping_add(self.s[0]);
        let t = self.s[1] << 17;
        self.s[2] ^= self.s[0];
        self.s[3] ^= self.s[1];
        self.s[1] ^= self.s[2];
        self.s[0] ^= self.s[3];
        self.s[2] ^= t;
        self.s[3] = self.s[3].rotate_left(45);
        result
    }

    /// Uniform float in [0.0, 1.0).
    #[inline(always)]
    pub fn next_f64(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 * (1.0 / ((1u64 << 53) as f64))
    }

    /// Uniform integer in [0, bound).
    #[inline(always)]
    pub fn gen_range(&mut self, bound: usize) -> usize {
        if bound <= 1 {
            return 0;
        }
        (self.next_u64() as usize) % bound
    }

    /// Uniform integer in [lo, hi] inclusive.
    #[inline(always)]
    pub fn randint(&mut self, lo: i32, hi: i32) -> i32 {
        let (a, b) = if lo <= hi { (lo, hi) } else { (hi, lo) };
        let span = (b - a + 1) as usize;
        a + self.gen_range(span) as i32
    }

    /// Pick an index from a non-empty slice of positive weights.
    #[inline]
    pub fn pick_weighted_f64(&mut self, weights: &[f64]) -> usize {
        let total: f64 = weights.iter().copied().sum();
        if total <= 0.0 {
            return self.gen_range(weights.len());
        }
        let mut r = self.next_f64() * total;
        for (i, &w) in weights.iter().enumerate() {
            r -= w;
            if r <= 0.0 {
                return i;
            }
        }
        weights.len().saturating_sub(1)
    }

    #[inline]
    pub fn pick_weighted_u32(&mut self, weights: &[u32]) -> usize {
        let total: u64 = weights.iter().map(|&w| w as u64).sum();
        if total == 0 {
            return self.gen_range(weights.len());
        }
        let mut r = self.next_u64() % total;
        for (i, &w) in weights.iter().enumerate() {
            let wu = w as u64;
            if r < wu {
                return i;
            }
            r -= wu;
        }
        weights.len().saturating_sub(1)
    }

    /// Sample up to `k` distinct indices from `0..n` without replacement (partial Fisher-Yates).
    pub fn sample_indices(&mut self, n: usize, k: usize, out: &mut Vec<usize>) {
        out.clear();
        let take = k.min(n);
        if take == 0 {
            return;
        }
        let mut pool: Vec<usize> = (0..n).collect();
        for i in 0..take {
            let j = i + self.gen_range(n - i);
            pool.swap(i, j);
            out.push(pool[i]);
        }
    }
}
