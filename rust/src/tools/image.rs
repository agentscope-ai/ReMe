use std::io::{self, Cursor};
use std::path::Path;

use base64::{Engine as _, engine::general_purpose::STANDARD};
use image::{
    DynamicImage, GenericImageView, ImageDecoder, ImageFormat, ImageReader, Limits,
    imageops::FilterType, metadata::Orientation,
};

use super::{invalid, read_file, relative, workspace};

#[derive(Clone, Copy, Debug, Default)]
pub enum ImageDetail {
    #[default]
    High,
    Original,
}

impl ImageDetail {
    fn dimensions(self, width: u32, height: u32) -> (u32, u32) {
        let (max_edge, max_tiles) = match self {
            Self::High => (2048, 2500),
            Self::Original => (6000, 10000),
        };
        let edge_ratio = (f64::from(max_edge) / f64::from(width.max(height))).min(1.0);
        let fit = |edge: u32| (f64::from(edge) * edge_ratio).round().max(1.0) as u32;
        let (width, height) = (fit(width), fit(height));
        if width.div_ceil(32) * height.div_ceil(32) <= max_tiles {
            return (width, height);
        }
        // Fit a whole grid of tiles while preserving the picture's aspect ratio.
        let (w, h) = (f64::from(width), f64::from(height));
        let columns = (f64::from(max_tiles) * w / h).sqrt().floor();
        let rows = (f64::from(max_tiles) * h / w).sqrt().floor();
        let scale = (columns * 32.0 / w).min(rows * 32.0 / h);
        ((w * scale).max(1.0) as u32, (h * scale).max(1.0) as u32)
    }
}

#[derive(Debug)]
pub struct ImagePreview {
    pub image_url: String,
    pub width: u32,
    pub height: u32,
}

/// Decode the first frame, apply its orientation, and return a bounded model-ready preview.
pub fn view_image(root: &Path, path: &Path, detail: ImageDetail) -> io::Result<ImagePreview> {
    let data = read_file(&workspace(root)?, relative(path)?, 32 * 1024 * 1024)?;
    prepare(data, detail)
}

fn prepare(data: Vec<u8>, detail: ImageDetail) -> io::Result<ImagePreview> {
    let mut reader = ImageReader::new(Cursor::new(&data)).with_guessed_format()?;
    let source_format = reader
        .format()
        .ok_or_else(|| invalid("unrecognized image format"))?;
    let mut limits = Limits::default();
    limits.max_alloc = Some(128 * 1024 * 1024);
    reader.limits(limits);
    let mut decoder = reader.into_decoder().map_err(image_error)?;
    let (w, h) = decoder.dimensions();
    if w == 0
        || h == 0
        || u64::from(w) * u64::from(h) > 32_000_000
        || decoder.total_bytes() > 128 * 1024 * 1024
    {
        return Err(invalid(
            "image exceeds the decoded image limits or is empty",
        ));
    }
    let orientation = decoder.orientation().map_err(image_error)?;
    let mut pixels = DynamicImage::from_decoder(decoder).map_err(image_error)?;
    pixels.apply_orientation(orientation);
    let (width, height) = detail.dimensions(pixels.width(), pixels.height());
    if (width, height) != pixels.dimensions() {
        pixels = pixels.resize_exact(width, height, FilterType::Triangle);
    }
    let format = match source_format {
        ImageFormat::Gif => ImageFormat::Png,
        other => other,
    };
    let bytes = if format == source_format
        && orientation == Orientation::NoTransforms
        && (w, h) == (width, height)
    {
        data
    } else {
        let mut buffer = Cursor::new(Vec::new());
        pixels.write_to(&mut buffer, format).map_err(image_error)?;
        buffer.into_inner()
    };
    let image_url = format!(
        "data:{};base64,{}",
        format.to_mime_type(),
        STANDARD.encode(bytes)
    );
    Ok(ImagePreview {
        image_url,
        width,
        height,
    })
}

fn image_error(error: image::ImageError) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, error)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn decodes_every_format_and_preserves_still_images_that_fit() {
        for format in [
            ImageFormat::Png,
            ImageFormat::Jpeg,
            ImageFormat::WebP,
            ImageFormat::Gif,
        ] {
            let mut source = Cursor::new(Vec::new());
            DynamicImage::new_rgb8(3, 2)
                .write_to(&mut source, format)
                .unwrap();
            let bytes = source.into_inner();
            let preview = prepare(bytes.clone(), ImageDetail::High).unwrap();
            let (_, data) = preview.image_url.split_once(',').unwrap();
            let output = STANDARD.decode(data).unwrap();
            assert_eq!(
                image::load_from_memory(&output).unwrap().dimensions(),
                (3, 2)
            );
            if format == ImageFormat::Gif {
                assert_eq!(image::guess_format(&output).unwrap(), ImageFormat::Png);
            } else {
                assert_eq!(output, bytes);
            }
        }
    }
}
