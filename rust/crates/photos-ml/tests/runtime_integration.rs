#![cfg(feature = "ml-assets")]

use std::io::Cursor;
use std::path::PathBuf;

use ente_ml::indexing::{
    AnalyzeImageRequest, ImageSource, RunClipTextRequest, analyze_image, run_clip_text,
};
use ente_photos_ml::runtime::{
    Error, Selection, is_clip_text_downloaded, is_indexing_downloaded, is_static_build, prepare,
    prepare_clip_text, prepare_clip_text_offline,
};

#[tokio::test]
async fn prepare_infer_release_and_reprepare_end_to_end() {
    if is_static_build() {
        return;
    }

    let assets_root = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(|dir| dir.parent())
        .expect("workspace rust directory")
        .join(".cache/assets");

    let img = image::RgbImage::from_fn(64, 64, |x, y| {
        image::Rgb([(x * 4) as u8, (y * 4) as u8, ((x + y) * 2) as u8])
    });
    let mut png_cursor = Cursor::new(Vec::new());
    image::DynamicImage::ImageRgb8(img)
        .write_to(&mut png_cursor, image::ImageFormat::Png)
        .expect("encode PNG");
    let png = png_cursor.into_inner();

    let cpu_runtime = prepare(&assets_root, Selection::indexing(false), false, |_| {})
        .await
        .expect("prepare CPU indexing runtime");
    assert!(is_indexing_downloaded(&assets_root, Selection::indexing(false)).unwrap());
    assert!(!cpu_runtime.gpu_enabled());
    assert!(cpu_runtime.ort_library_path().is_file());

    // Overlapping indexing runtime is rejected without altering the active one.
    assert!(matches!(
        prepare(&assets_root, Selection::indexing(false), true, |_| {}).await,
        Err(Error::RuntimeBusy)
    ));

    let cpu_result = analyze_image(AnalyzeImageRequest {
        file_id: 1,
        source: ImageSource::Bytes(png.clone()),
        run_faces: true,
        run_clip: true,
        run_pets: false,
        generate_face_crops: false,
        model_paths: cpu_runtime.model_paths().clone(),
    })
    .expect("CPU analyze_image");
    assert_eq!(cpu_result.clip.as_ref().unwrap().embedding.len(), 512);
    assert!(cpu_result.faces.is_some());
    assert!(!cpu_result.used_coreml);
    assert!(!cpu_result.used_webgpu);

    // Preparing CLIP text while a CPU indexing runtime is active leaves CPU policy intact.
    let clip_text = prepare_clip_text(&assets_root, |_| {})
        .await
        .expect("prepare CLIP text runtime");
    assert!(is_clip_text_downloaded(&assets_root).unwrap());
    assert!(matches!(
        prepare_clip_text_offline(&assets_root).await,
        Err(Error::RuntimeBusy)
    ));

    let text_embedding = run_clip_text(RunClipTextRequest {
        text: "a sunny beach".to_string(),
        model_path: clip_text.model_path().to_string_lossy().into_owned(),
        vocab_path: clip_text.vocab_path().to_string_lossy().into_owned(),
    })
    .expect("run_clip_text")
    .embedding;
    assert_eq!(text_embedding.len(), 512);

    let cpu_after_text = analyze_image(AnalyzeImageRequest {
        file_id: 2,
        source: ImageSource::Bytes(png.clone()),
        run_faces: true,
        run_clip: true,
        run_pets: false,
        generate_face_crops: false,
        model_paths: cpu_runtime.model_paths().clone(),
    })
    .expect("CPU analyze_image after CLIP text");
    assert!(!cpu_after_text.used_coreml);
    assert!(!cpu_after_text.used_webgpu);

    clip_text.release();

    // Offline CLIP text preparation works once downloaded and matches embeddings.
    let offline_clip_text = prepare_clip_text_offline(&assets_root)
        .await
        .expect("offline CLIP text runtime");
    let offline_embedding = run_clip_text(RunClipTextRequest {
        text: "a sunny beach".to_string(),
        model_path: offline_clip_text
            .model_path()
            .to_string_lossy()
            .into_owned(),
        vocab_path: offline_clip_text
            .vocab_path()
            .to_string_lossy()
            .into_owned(),
    })
    .expect("offline run_clip_text")
    .embedding;
    let max_diff = text_embedding
        .iter()
        .zip(&offline_embedding)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f32, f32::max);
    assert!(max_diff < 1e-5, "embedding drift after reload: {max_diff}");
    offline_clip_text.release();

    // Release CPU runtime and re-prepare with GPU enabled.
    cpu_runtime.release();

    let gpu_runtime = prepare(&assets_root, Selection::indexing(false), true, |_| {})
        .await
        .expect("re-prepare GPU indexing runtime");
    assert!(gpu_runtime.gpu_enabled());
    let gpu_result = analyze_image(AnalyzeImageRequest {
        file_id: 3,
        source: ImageSource::Bytes(png),
        run_faces: true,
        run_clip: true,
        run_pets: false,
        generate_face_crops: false,
        model_paths: gpu_runtime.model_paths().clone(),
    })
    .expect("GPU analyze_image");
    assert_eq!(gpu_result.clip.as_ref().unwrap().embedding.len(), 512);
    assert!(gpu_result.faces.is_some());
    #[cfg(target_os = "macos")]
    assert!(gpu_result.used_coreml);
    gpu_runtime.release();
}
