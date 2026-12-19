//! Fondations indépendantes du rendu : horloge, configuration et hash déterministe.

use serde::{de::DeserializeOwned, Serialize};
use std::{fs, path::Path};

/// Installe un hook qui enregistre un rapport de panique horodaté dans `crash/`.
pub fn install_crash_handler() {
    std::panic::set_hook(Box::new(|info| {
        let timestamp_ns = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap_or_default()
            .as_nanos();
        let _ = fs::create_dir_all("crash");
        let path = format!("crash/panic-{timestamp_ns}.txt");
        let report = format!("timestamp_unix_ns: {timestamp_ns}\n{info}\n");
        let _ = fs::write(path, report);
    }));
}

/// Temps monotone depuis la création de l'horloge.
#[derive(Debug)]
pub struct Clock {
    start: std::time::Instant,
    previous: std::time::Instant,
    frame_index: u64,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Tick {
    pub time: f64,
    pub dt: f32,
    pub frame_index: u64,
}

impl Default for Clock {
    fn default() -> Self {
        let now = std::time::Instant::now();
        Self {
            start: now,
            previous: now,
            frame_index: 0,
        }
    }
}

impl Clock {
    pub fn tick(&mut self) -> Tick {
        let now = std::time::Instant::now();
        let result = Tick {
            time: now.duration_since(self.start).as_secs_f64(),
            dt: now.duration_since(self.previous).as_secs_f32(),
            frame_index: self.frame_index,
        };
        self.previous = now;
        self.frame_index += 1;
        result
    }
}

pub fn init_logging() {
    let _ = tracing_subscriber::fmt()
        .with_env_filter(tracing_subscriber::EnvFilter::from_default_env())
        .try_init();
}

pub fn load_config<T: DeserializeOwned>(path: &Path) -> anyhow::Result<T> {
    let text = fs::read_to_string(path)?;
    let value = match path.extension().and_then(|x| x.to_str()) {
        Some("toml") => toml::from_str(&text)?,
        _ => ron::from_str(&text)?,
    };
    Ok(value)
}

pub fn write_config<T: Serialize>(path: &Path, value: &T) -> anyhow::Result<()> {
    let text = match path.extension().and_then(|x| x.to_str()) {
        Some("toml") => toml::to_string_pretty(value)?,
        _ => ron::ser::to_string_pretty(value, ron::ser::PrettyConfig::default())?,
    };
    fs::write(path, text)?;
    Ok(())
}

/// PCG-XSH-RR 32, séquence déterministe.
pub fn pcg32(state: &mut u64) -> u32 {
    pcg32_with_increment(state, 1442695040888963407)
}

fn pcg32_with_increment(state: &mut u64, increment: u64) -> u32 {
    let old = *state;
    *state = old
        .wrapping_mul(6364136223846793005)
        .wrapping_add(increment);
    let x = (((old >> 18) ^ old) >> 27) as u32;
    x.rotate_right((old >> 59) as u32)
}

/// Générateur PCG32 initialisé avec la routine de référence `pcg32_srandom_r`.
#[derive(Clone, Debug)]
pub struct Pcg32 {
    state: u64,
    increment: u64,
}

impl Pcg32 {
    pub fn new(seed: u64, sequence: u64) -> Self {
        let increment = sequence.wrapping_shl(1) | 1;
        let mut state = 0;
        pcg32_with_increment(&mut state, increment);
        state = state.wrapping_add(seed);
        pcg32_with_increment(&mut state, increment);
        Self { state, increment }
    }

    pub fn next_u32(&mut self) -> u32 {
        pcg32_with_increment(&mut self.state, self.increment)
    }
}

/// xxHash64, seedable (implémentation compacte compatible avec le format standard).
pub fn xxhash64(data: &[u8], seed: u64) -> u64 {
    const P1: u64 = 11400714785074694791;
    const P2: u64 = 14029467366897019727;
    const P3: u64 = 1609587929392839161;
    const P4: u64 = 9650029242287828579;
    const P5: u64 = 2870177450012600261;
    fn round(a: u64, x: u64) -> u64 {
        a.wrapping_add(x.wrapping_mul(14029467366897019727))
            .rotate_left(31)
            .wrapping_mul(11400714785074694791)
    }
    let mut offset = 0;
    let mut h;
    if data.len() >= 32 {
        let mut v1 = seed.wrapping_add(P1).wrapping_add(P2);
        let mut v2 = seed.wrapping_add(P2);
        let mut v3 = seed;
        let mut v4 = seed.wrapping_sub(P1);
        while offset <= data.len() - 32 {
            v1 = round(
                v1,
                u64::from_le_bytes(data[offset..offset + 8].try_into().unwrap()),
            );
            offset += 8;
            v2 = round(
                v2,
                u64::from_le_bytes(data[offset..offset + 8].try_into().unwrap()),
            );
            offset += 8;
            v3 = round(
                v3,
                u64::from_le_bytes(data[offset..offset + 8].try_into().unwrap()),
            );
            offset += 8;
            v4 = round(
                v4,
                u64::from_le_bytes(data[offset..offset + 8].try_into().unwrap()),
            );
            offset += 8;
        }
        h = v1
            .rotate_left(1)
            .wrapping_add(v2.rotate_left(7))
            .wrapping_add(v3.rotate_left(12))
            .wrapping_add(v4.rotate_left(18));
        for value in [v1, v2, v3, v4] {
            h ^= round(0, value);
            h = h.wrapping_mul(P1).wrapping_add(P4);
        }
    } else {
        h = seed.wrapping_add(P5);
    }
    h = h.wrapping_add(data.len() as u64);
    while offset + 8 <= data.len() {
        h ^= round(
            0,
            u64::from_le_bytes(data[offset..offset + 8].try_into().unwrap()),
        );
        h = h.rotate_left(27).wrapping_mul(P1).wrapping_add(P4);
        offset += 8;
    }
    if offset + 4 <= data.len() {
        h ^= (u32::from_le_bytes(data[offset..offset + 4].try_into().unwrap()) as u64)
            .wrapping_mul(P1);
        h = h.rotate_left(23).wrapping_mul(P2).wrapping_add(P3);
        offset += 4;
    }
    while offset < data.len() {
        h ^= (data[offset] as u64).wrapping_mul(P5);
        h = h.rotate_left(11).wrapping_mul(P1);
        offset += 1;
    }
    h ^= h >> 33;
    h = h.wrapping_mul(P2);
    h ^= h >> 29;
    h = h.wrapping_mul(P3);
    h ^ (h >> 32)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn pcg_is_deterministic() {
        let mut rng = Pcg32::new(42, 54);
        assert_eq!(rng.next_u32(), 0xa15c02b7);
        assert_eq!(rng.next_u32(), 0x7b47f409);
        assert_eq!(rng.next_u32(), 0xba1d3330);
    }
    #[test]
    fn xxhash_known_empty() {
        assert_eq!(xxhash64(b"", 0), 0xef46db3751d8e999);
        assert_eq!(xxhash64(b"a", 0), 0xd24ec4f1a98c6e5b);
        assert_eq!(xxhash64(b"abc", 0), 0x44bc2cf5ad770999);
        assert_eq!(
            xxhash64(&(0u8..100).collect::<Vec<_>>(), 0),
            0x6ac1e58032166597
        );
    }
    #[test]
    fn clock_advances() {
        let mut c = Clock::default();
        assert_eq!(c.tick().frame_index, 0);
        assert_eq!(c.tick().frame_index, 1);
    }
}
