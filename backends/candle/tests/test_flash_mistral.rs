#![allow(dead_code, unused_imports)]
mod common;

use crate::common::{sort_embeddings, SnapshotEmbeddings};
use anyhow::Result;
use common::{batch, cosine_matcher, download_artifacts, load_tokenizer};
use text_embeddings_backend_candle::CandleBackend;
use text_embeddings_backend_core::{Backend, ModelType, Pool};

#[test]
#[serial_test::serial]
#[cfg(all(feature = "cuda", feature = "flash-attn"))]
fn test_flash_mistral() -> Result<()> {
    let (model_root, _) = download_artifacts("Salesforce/SFR-Embedding-2_R", None, None)?;
    let tokenizer = load_tokenizer(&model_root)?;

    let backend = CandleBackend::new(
        &model_root,
        "float16".to_string(),
        ModelType::Embedding(Pool::Mean),
        None,
    )?;

    let input_batch = batch(
        vec![
            tokenizer.encode("What is Deep Learning?", true).unwrap(),
            tokenizer.encode("Deep Learning is...", true).unwrap(),
            tokenizer.encode("What is Deep Learning?", true).unwrap(),
        ],
        [0, 1, 2].to_vec(),
        vec![],
    );

    let matcher = cosine_matcher();

    let (pooled_embeddings, _) = sort_embeddings(backend.embed(input_batch)?);
    let embeddings_batch = SnapshotEmbeddings::from(pooled_embeddings);
    insta::assert_yaml_snapshot!("mistral_batch", embeddings_batch, &matcher);

    let input_single = batch(
        vec![tokenizer.encode("What is Deep Learning?", true).unwrap()],
        [0].to_vec(),
        vec![],
    );

    let (pooled_embeddings, _) = sort_embeddings(backend.embed(input_single)?);
    let embeddings_single = SnapshotEmbeddings::from(pooled_embeddings);

    insta::assert_yaml_snapshot!("mistral_single", embeddings_single, &matcher);
    assert_eq!(embeddings_batch[0], embeddings_single[0]);
    assert_eq!(embeddings_batch[2], embeddings_single[0]);

    Ok(())
}

const QUERIES: [&str; 4] = [
    "Write a Python function that counts the frequency of each element in a list of lists.",
    "Write a function that orders a dictionary with tuple keys by the product of each key's tuple values.",
    "What symptoms and common triggers help distinguish eczema from other inflammatory skin conditions?",
    "How can someone reduce exposure to pollen during allergy season?",
];

const DOCUMENTS: [&str; 4] = [
    "def frequency_lists(list1):\n    flattened = [item for sublist in list1 for item in sublist]\n    counts = {}\n    for item in flattened:\n        if item in counts:\n            counts[item] += 1\n        else:\n            counts[item] = 1\n    return counts",
    "def sort_dict_item(test_dict):\n    return {key: test_dict[key] for key in sorted(test_dict.keys(), key=lambda ele: ele[0] * ele[1])}",
    "Eczema commonly causes itchy, dry, inflamed patches of skin. The affected areas may look red, scaly, cracked, or darker than the surrounding skin depending on skin tone. Symptoms can flare after exposure to irritants, allergens, stress, or changes in weather.",
    "People with pollen allergy can reduce exposure by staying indoors on dry, windy days, avoiding early-morning outdoor activity, and going outside after rain when pollen levels are lower. They should check pollen forecasts, close windows and doors when counts are high, and consider starting allergy medication before symptoms begin if high pollen is expected. After being outside, showering, changing clothes, avoiding outdoor laundry drying, and wearing a face mask for yard work can help limit pollen contact.",
];

fn load_ministral3() -> Result<(tokenizers::Tokenizer, CandleBackend)> {
    let (model_root, _) = download_artifacts(
        "nvidia/Nemotron-3-Embed-1B-BF16",
        Some("c0c9fea93ea424587517f2c59e20db9f1d6bf615"),
        None,
    )?;
    let tokenizer = load_tokenizer(&model_root)?;
    let backend = CandleBackend::new(
        &model_root,
        "float16".to_string(),
        ModelType::Embedding(Pool::Mean),
        None,
    )?;
    Ok((tokenizer, backend))
}

fn normalize(v: &[f32]) -> Vec<f32> {
    let norm = v.iter().map(|x| x * x).sum::<f32>().sqrt();
    v.iter().map(|x| x / norm).collect()
}

fn dot(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

#[test]
#[serial_test::serial]
#[cfg(all(feature = "cuda", feature = "flash-attn"))]
fn test_flash_ministral3() -> Result<()> {
    let (tokenizer, backend) = load_ministral3()?;

    let inputs: Vec<String> = QUERIES
        .iter()
        .map(|q| format!("query: {q}"))
        .chain(DOCUMENTS.iter().map(|d| format!("passage: {d}")))
        .collect();
    let encodings = inputs
        .iter()
        .map(|s| tokenizer.encode(s.as_str(), true).unwrap())
        .collect();

    let (pooled, _) = sort_embeddings(backend.embed(batch(encodings, (0..8).collect(), vec![]))?);
    assert!(pooled.iter().flatten().all(|x| x.is_finite()));

    // Transformers example output from the model card
    let expected = [
        [0.8069, 0.0252, 0.0001, -0.0312],
        [0.0446, 0.6466, -0.0514, 0.0385],
        [-0.0098, -0.0410, 0.6450, 0.0998],
        [-0.0215, 0.0212, 0.1197, 0.7679],
    ];
    let normed: Vec<Vec<f32>> = pooled.iter().map(|e| normalize(e)).collect();
    for q in 0..4 {
        for d in 0..4 {
            let score = dot(&normed[q], &normed[4 + d]);
            assert!(
                (score - expected[q][d]).abs() < 0.01,
                "scores[{q}][{d}] = {score}, expected {}",
                expected[q][d]
            );
        }
    }

    let matcher = cosine_matcher();
    let embeddings_batch = SnapshotEmbeddings::from(pooled);
    insta::assert_yaml_snapshot!("ministral3_batch", embeddings_batch, &matcher);

    let input_single = batch(
        vec![tokenizer.encode(inputs[0].as_str(), true).unwrap()],
        [0].to_vec(),
        vec![],
    );
    let (pooled, _) = sort_embeddings(backend.embed(input_single)?);
    let embeddings_single = SnapshotEmbeddings::from(pooled);
    assert_eq!(embeddings_batch[0], embeddings_single[0]);

    Ok(())
}

#[test]
#[serial_test::serial]
#[cfg(all(feature = "cuda", feature = "flash-attn"))]
fn test_flash_ministral3_long() -> Result<()> {
    let (tokenizer, backend) = load_ministral3()?;

    let mut text = DOCUMENTS[3].to_string();
    let long = loop {
        let encoding = tokenizer.encode(text.as_str(), true).unwrap();
        if encoding.len() > 16_500 {
            break encoding;
        }
        text = format!("{text} {}", DOCUMENTS[3]);
    };
    assert!(long.len() > 16384);

    let query = tokenizer
        .encode(format!("query: {}", QUERIES[0]), true)
        .unwrap();
    let (batched, _) =
        sort_embeddings(backend.embed(batch(vec![query, long.clone()], vec![0, 1], vec![]))?);
    let (single, _) = sort_embeddings(backend.embed(batch(vec![long], vec![0], vec![]))?);

    assert!(batched
        .iter()
        .chain(&single)
        .flatten()
        .all(|x| x.is_finite()));
    let cosine = dot(&normalize(&batched[1]), &normalize(&single[0]));
    assert!(cosine > 0.9999, "cosine = {cosine}");

    Ok(())
}
