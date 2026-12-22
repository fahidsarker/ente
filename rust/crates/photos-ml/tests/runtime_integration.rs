#![cfg(feature = "ml-assets")]

use std::io::Cursor;
use std::path::{Path, PathBuf};

use ente_ml::face::FaceDetectorFormatError;
use ente_ml::indexing::{
    AnalyzeImageRequest, FaceDetectionMode, ImageSource, RunClipTextRequest, analyze_image,
    check_face_detector, run_clip_text,
};
use ente_ml::ocr::DetectTextInBytesRequest;
use ente_ml::types::FaceResult;
use ente_photos_ml::CancellationToken;
use ente_photos_ml::runtime::{
    Config, Error, Execution, FaceDetector, Selection, is_clip_text_downloaded,
    is_indexing_downloaded, is_static_build, prepare, prepare_clip_text, prepare_clip_text_offline,
    prepare_with,
};

/// One indexing runtime can be active at a time.
static RUNTIME: tokio::sync::Mutex<()> = tokio::sync::Mutex::const_new(());

fn assets_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(|dir| dir.parent())
        .expect("workspace rust directory")
        .join(".cache/assets")
}

#[tokio::test]
async fn prepare_infer_release_and_reprepare_end_to_end() {
    if is_static_build() {
        return;
    }
    let _runtime = RUNTIME.lock().await;

    let assets_root = assets_root();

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
        face_detection: ente_ml::indexing::FaceDetectionMode::Standard,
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
        face_detection: ente_ml::indexing::FaceDetectionMode::Standard,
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
        face_detection: ente_ml::indexing::FaceDetectionMode::Standard,
        model_paths: gpu_runtime.model_paths().clone(),
    })
    .expect("GPU analyze_image");
    assert_eq!(gpu_result.clip.as_ref().unwrap().embedding.len(), 512);
    assert!(gpu_result.faces.is_some());
    #[cfg(target_os = "macos")]
    assert!(gpu_result.used_coreml);
    gpu_runtime.release();
}

/// A 6000x4000 photo of a crowd far away: copies of `people.jpeg` three
/// times its size, whose faces are too small for the whole-image pass, and
/// one copy ten times its size, whose faces it finds.
fn crowd() -> Vec<u8> {
    let people = image::load_from_memory(include_bytes!(
        "../../../../infra/ml/playground/data/people.jpeg"
    ))
    .expect("decode people.jpeg")
    .to_rgb8();
    let scaled = |factor: u32| {
        image::imageops::resize(
            &people,
            people.width() * factor,
            people.height() * factor,
            image::imageops::FilterType::Triangle,
        )
    };
    let mut canvas = image::RgbImage::from_pixel(6000, 4000, image::Rgb([128, 128, 128]));
    let near = scaled(10);
    image::imageops::overlay(&mut canvas, &near, 100, 2100);
    let far = scaled(3);
    for (x, y) in [
        (3100, 300),
        (4900, 300),
        (3100, 1500),
        (4900, 1500),
        (300, 300),
        (1300, 1000),
    ] {
        image::imageops::overlay(&mut canvas, &far, x, y);
    }
    let mut jpeg = Cursor::new(Vec::new());
    image::DynamicImage::ImageRgb8(canvas)
        .write_to(&mut jpeg, image::ImageFormat::Jpeg)
        .expect("encode JPEG");
    jpeg.into_inner()
}

fn iou(a: &FaceResult, b: &FaceResult) -> f32 {
    let [a, b] = [a.detection.box_xyxy, b.detection.box_xyxy];
    let width = (a[2].min(b[2]) - a[0].max(b[0])).max(0.0);
    let height = (a[3].min(b[3]) - a[1].max(b[1])).max(0.0);
    let area = |r: [f32; 4]| (r[2] - r[0]) * (r[3] - r[1]);
    width * height / (area(a) + area(b) - width * height)
}

#[tokio::test]
async fn tiled_detection_finds_smaller_faces_and_custom_detectors_are_checked() {
    if is_static_build() {
        return;
    }
    let _runtime = RUNTIME.lock().await;
    let assets_root = assets_root();
    let runtime = prepare(&assets_root, Selection::indexing(false), false, |_| {})
        .await
        .expect("prepare CPU indexing runtime");
    let paths = runtime.model_paths().clone();
    let crowd = crowd();
    let faces = |mode| {
        analyze_image(AnalyzeImageRequest {
            file_id: 9,
            source: ImageSource::Bytes(crowd.clone()),
            run_faces: true,
            run_clip: false,
            run_pets: false,
            generate_face_crops: false,
            face_detection: mode,
            model_paths: paths.clone(),
        })
        .expect("analyze the crowd")
        .faces
        .expect("faces")
    };
    let standard = faces(FaceDetectionMode::Standard);
    let tiled = faces(FaceDetectionMode::Tiled);
    assert!(!standard.is_empty());
    assert!(
        tiled.len() > standard.len(),
        "tiled {} faces, standard {}",
        tiled.len(),
        standard.len()
    );
    for face in &standard {
        assert!(
            tiled.iter().any(|tiled| iou(face, tiled) >= 0.4),
            "{:?} has no tiled match",
            face.detection.box_xyxy
        );
    }

    // The bundled detector has the format; the CLIP image model doesn't.
    assert_eq!(check_face_detector(&paths.face_detection), Ok(()));
    assert!(matches!(
        check_face_detector(&paths.clip_image),
        Err(FaceDetectorFormatError::InputShape(_) | FaceDetectorFormatError::OutputShape(_))
    ));
    runtime.release();

    let custom_dir = tempfile::tempdir().unwrap();
    let custom = custom_dir.path().join("detector.onnx");
    std::fs::copy(&paths.face_detection, &custom).unwrap();
    let config = |face_detector| Config {
        execution: Execution::Cpu,
        face_detector,
    };
    let detector = FaceDetector::custom(&custom).unwrap();
    assert!(detector.id().starts_with("custom:"));
    let runtime = prepare_with(
        &assets_root,
        Selection::indexing(false),
        &config(detector.clone()),
        CancellationToken::default(),
        |_| {},
    )
    .await
    .expect("prepare with a custom face detector");
    assert_eq!(
        runtime.model_paths().face_detection,
        custom.to_string_lossy()
    );
    assert_eq!(runtime.face_detector(), &detector);
    runtime.release();

    let wrong = FaceDetector::custom(Path::new(&paths.clip_image)).unwrap();
    assert!(matches!(
        prepare_with(
            &assets_root,
            Selection::indexing(false),
            &config(wrong),
            CancellationToken::default(),
            |_| {},
        )
        .await,
        Err(Error::FaceDetectorFormat { .. })
    ));
}

#[tokio::test]
async fn the_text_in_a_photo_is_read_from_its_bytes() {
    if is_static_build() {
        return;
    }
    let _runtime = RUNTIME.lock().await;
    let assets_root = assets_root();
    let selection = Selection::indexing(false).with_ocr(true);
    let runtime = prepare(&assets_root, selection, false, |_| {})
        .await
        .expect("prepare CPU indexing runtime with OCR");
    assert!(is_indexing_downloaded(&assets_root, selection).unwrap());
    let engine = runtime.ocr().expect("the OCR engine is loaded").clone();

    let sign = include_bytes!("fixtures/bakery-sign.png");
    let read = engine
        .detect_text_in_bytes(&DetectTextInBytesRequest {
            image: sign,
            include_all_confidence_scores: false,
        })
        .expect("read the sign");
    assert_eq!((read.image_width, read.image_height), (1200, 400));
    assert_eq!(
        ente_photos_ml::caption::ocr_text(&read.blocks).as_deref(),
        Some("BAKERY · OPEN DAILY"),
        "{:?}",
        read.blocks
    );
    assert!(
        engine
            .detect_text_in_bytes(&DetectTextInBytesRequest {
                image: b"not an image",
                include_all_confidence_scores: false,
            })
            .is_err()
    );
    drop(engine);
    runtime.release();

    let without = prepare(&assets_root, Selection::indexing(false), false, |_| {})
        .await
        .expect("prepare CPU indexing runtime");
    assert!(without.ocr().is_none());
    without.release();
}
