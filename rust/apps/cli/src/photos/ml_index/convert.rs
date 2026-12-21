//! Running `sips` or `vips` to convert camera RAW, HEIC and similar files to
//! JPEG when the decoder can't read them.

use std::{ffi::OsString, io, time::Duration};

use ente_photos_ml::convert::{ConvertTool, JpegConverter};

use crate::photos::upload::tools::InstalledTools;

/// A large RAW file takes a few seconds; this only stops a tool that hangs.
const TIMEOUT: Duration = Duration::from_secs(120);

impl JpegConverter for InstalledTools {
    fn run(&self, tool: ConvertTool, args: &[OsString]) -> io::Result<()> {
        InstalledTools::run(self, tool.binary_name(), args, TIMEOUT).map(drop)
    }
}
