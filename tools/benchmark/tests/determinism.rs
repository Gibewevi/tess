//! Deux rendus de la scène fixe dans des contextes neufs doivent être identiques bit à bit.
//! Saute proprement (test vert) si aucun adaptateur GPU n'est disponible, par exemple sur le runner CI.

#[test]
fn two_fresh_renders_are_bit_identical() {
    let Some(first) = tess_benchmark::capture_fresh().expect("rendu 1") else {
        eprintln!("aucun adaptateur GPU trouvé : test de déterminisme sauté");
        return;
    };
    let second = tess_benchmark::capture_fresh()
        .expect("rendu 2")
        .expect("adaptateur disparu entre les deux rendus");
    assert_eq!(
        (first.width, first.height),
        (tess_benchmark::WIDTH, tess_benchmark::HEIGHT)
    );
    assert_eq!(
        first.pixels.len(),
        (tess_benchmark::WIDTH * tess_benchmark::HEIGHT * 4) as usize
    );
    println!(
        "hash 1 = {}, hash 2 = {}",
        first.hash_hex(),
        second.hash_hex()
    );
    assert_eq!(first.hash, second.hash, "hash xxhash64 différents");
    assert!(first.pixels == second.pixels, "pixels différents");
    // La scène n'est pas uniforme : le dégradé varie en x et en y.
    assert_ne!(first.pixels[..4], first.pixels[first.pixels.len() - 4..]);
}
