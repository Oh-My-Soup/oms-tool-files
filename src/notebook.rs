//! Jupyter notebook (`.ipynb`) read-only cell view projection for `read_file`.
//!
//! Projects nbformat JSON cells onto a readable text representation with
//! `# %% [code|markdown|raw] cell:N` headers, escaping literal `# %%` lines inside cell
//! sources so cell boundaries remain unambiguous. Pass `:raw` to `read_file` when editing the
//! underlying JSON file directly.

use std::fmt;

use serde_json::Value;

/// Supported Jupyter notebook cell types.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NotebookCellType {
    /// Executable code cell.
    Code,
    /// Markdown narrative cell.
    Markdown,
    /// Raw text cell.
    Raw,
}

impl NotebookCellType {
    fn parse(value: &str) -> Option<Self> {
        match value {
            "code" => Some(Self::Code),
            "markdown" => Some(Self::Markdown),
            "raw" => Some(Self::Raw),
            _ => None,
        }
    }

    /// Canonical lowercase nbformat `cell_type` string.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Code => "code",
            Self::Markdown => "markdown",
            Self::Raw => "raw",
        }
    }
}

/// Failure decoding a `.ipynb` notebook payload into a read-only cell view.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum NotebookError {
    /// Payload was not valid JSON.
    InvalidJson { display: String },
    /// Top-level JSON value was not an object.
    NotObject { display: String },
    /// Top-level object lacked a `cells` array.
    MissingCells { display: String },
    /// A cell lacked a valid `cell_type` (`code`, `markdown`, or `raw`).
    InvalidCell { index: usize, display: String },
}

impl fmt::Display for NotebookError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidJson { display } => {
                write!(formatter, "Invalid JSON in notebook: {display}")
            }
            Self::NotObject { display } => {
                write!(
                    formatter,
                    "Invalid notebook structure (expected object): {display}"
                )
            }
            Self::MissingCells { display } => {
                write!(
                    formatter,
                    "Invalid notebook structure (missing cells array): {display}"
                )
            }
            Self::InvalidCell { index, display } => {
                write!(formatter, "Invalid notebook cell {index} in {display}")
            }
        }
    }
}

impl std::error::Error for NotebookError {}

/// Read-only cell text projection of a `.ipynb` notebook along with cell metadata.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NotebookProjection {
    /// Read-only `# %% [type] cell:N` cell view (LF-normalized).
    pub text: String,
    /// Total number of cells in the notebook.
    pub cell_count: usize,
    /// Optional kernel language name declared in `metadata.kernelspec.language` or
    /// `metadata.language_info.name`.
    pub language: Option<String>,
}

/// Returns `true` when `path` has a `.ipynb` extension (case-insensitive).
pub fn is_notebook_path(path: &str) -> bool {
    let file_name = path.rsplit('/').next().unwrap_or(path);
    file_name
        .rsplit_once('.')
        .is_some_and(|(stem, ext)| !stem.is_empty() && ext.eq_ignore_ascii_case("ipynb"))
}

/// Project nbformat `.ipynb` JSON into a read-only cell view (`# %% [type] cell:N`).
pub fn notebook_to_cell_view(
    raw_json: &str,
    display: &str,
) -> Result<NotebookProjection, NotebookError> {
    let trimmed = raw_json.strip_prefix('\u{FEFF}').unwrap_or(raw_json);
    let parsed: Value = serde_json::from_str(trimmed).map_err(|_| NotebookError::InvalidJson {
        display: display.to_owned(),
    })?;
    let object = parsed.as_object().ok_or_else(|| NotebookError::NotObject {
        display: display.to_owned(),
    })?;
    let cells = object
        .get("cells")
        .and_then(Value::as_array)
        .ok_or_else(|| NotebookError::MissingCells {
            display: display.to_owned(),
        })?;

    let language = object
        .get("metadata")
        .and_then(Value::as_object)
        .and_then(|meta| {
            meta.get("language_info")
                .and_then(Value::as_object)
                .and_then(|info| info.get("name"))
                .and_then(Value::as_str)
                .or_else(|| {
                    meta.get("kernelspec")
                        .and_then(Value::as_object)
                        .and_then(|spec| spec.get("language"))
                        .and_then(Value::as_str)
                })
        })
        .map(str::to_owned);

    let mut sections = Vec::with_capacity(cells.len());
    for (index, cell) in cells.iter().enumerate() {
        let cell_obj = cell.as_object().ok_or_else(|| NotebookError::InvalidCell {
            index,
            display: display.to_owned(),
        })?;
        let cell_type = cell_obj
            .get("cell_type")
            .and_then(Value::as_str)
            .and_then(NotebookCellType::parse)
            .ok_or_else(|| NotebookError::InvalidCell {
                index,
                display: display.to_owned(),
            })?;

        let raw_source = source_to_lf_text(cell_obj.get("source"));
        let source = escape_marker_like_lines(&raw_source);
        let kind = cell_type.as_str();
        if source.is_empty() {
            sections.push(format!("# %% [{kind}] cell:{index}"));
        } else {
            sections.push(format!("# %% [{kind}] cell:{index}\n{source}"));
        }
    }

    Ok(NotebookProjection {
        text: sections.join("\n"),
        cell_count: cells.len(),
        language,
    })
}

fn source_to_lf_text(source: Option<&Value>) -> String {
    let combined = match source {
        Some(Value::String(text)) => text.clone(),
        Some(Value::Array(lines)) => lines.iter().filter_map(Value::as_str).collect::<String>(),
        _ => String::new(),
    };
    if !combined.contains('\r') {
        return combined;
    }
    combined.replace("\r\n", "\n").replace('\r', "\n")
}

fn escape_marker_like_lines(source: &str) -> String {
    if !source.contains("# %%") {
        return source.to_owned();
    }
    source
        .split('\n')
        .map(|line| {
            if is_marker_like_line(line) {
                line.replacen("# %", "# %%", 1)
            } else {
                line.to_owned()
            }
        })
        .collect::<Vec<_>>()
        .join("\n")
}

fn is_marker_like_line(line: &str) -> bool {
    let Some(after_prefix) = line.strip_prefix("# %%") else {
        return false;
    };
    let body = after_prefix.trim_start_matches('%');
    let Some((kind, rest)) = body
        .strip_prefix(" [")
        .and_then(|tail| tail.split_once(']'))
    else {
        return false;
    };
    if NotebookCellType::parse(kind).is_none() {
        return false;
    }
    if rest.is_empty() {
        return true;
    }
    rest.strip_prefix(" cell:").is_some_and(|digits| {
        !digits.is_empty() && digits.bytes().all(|byte| byte.is_ascii_digit())
    })
}
