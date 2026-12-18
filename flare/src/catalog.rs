// SPDX-License-Identifier: Apache-2.0
//! Published Hub discovery hints; signed core inspection remains authoritative.
use serde::{Deserialize, de::DeserializeOwned};
use serde_json::Value;
use std::{
    collections::{BTreeMap, BTreeSet},
    sync::{
        Mutex,
        atomic::{AtomicBool, AtomicUsize, Ordering},
    },
    time::{Duration, Instant},
};

fn null_default<'de, D: serde::Deserializer<'de>, T: Deserialize<'de> + Default>(
    deserializer: D,
) -> Result<T, D::Error> {
    Ok(Option::<T>::deserialize(deserializer)?.unwrap_or_default())
}

/// A download hint for the selected platform. Only signed core inspection and
/// the runtime's memory planner can establish whether a deployment will load.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum PublishedBuild {
    #[default]
    Unknown,
    SingleGpu,
    Unavailable(&'static str),
}

impl PublishedBuild {
    pub fn reason(self) -> &'static str {
        match self {
            Self::Unknown => "Single-GPU support unknown",
            Self::SingleGpu => "Single-GPU build listed",
            Self::Unavailable(reason) => reason,
        }
    }
}

#[derive(Clone, Debug, Default, Deserialize)]
#[serde(default)]
pub struct CatalogEntry {
    #[serde(deserialize_with = "null_default")]
    pub id: String,
    #[serde(deserialize_with = "null_default")]
    pub downloads: u64,
    #[serde(deserialize_with = "null_default")]
    pub tags: Vec<String>,
    #[serde(deserialize_with = "null_default")]
    pub author: String,
    #[serde(alias = "pipeline_tag", deserialize_with = "null_default")]
    pub task: String,
    #[serde(deserialize_with = "null_default")]
    pub license: String,
    #[serde(deserialize_with = "null_default")]
    pub quantization: String,
    pub context_tokens: Option<u64>,
    pub parameter_count: Option<u64>,
    #[serde(deserialize_with = "null_default")]
    pub hardware: String,
    #[serde(skip_deserializing)]
    pub published_build: PublishedBuild,
    #[serde(deserialize_with = "null_default")]
    pub revision: String,
    #[serde(deserialize_with = "null_default")]
    pub revision_commit: String,
    #[serde(deserialize_with = "null_default")]
    pub revision_updated_at: String,
    /// Every file in one commit's inventory, including documentation. This is
    /// neither the selected deployment's transfer size nor its memory budget.
    pub revision_bytes: Option<u64>,
    #[serde(deserialize_with = "null_default")]
    pub base_model: String,
}

#[derive(Clone, Default, Deserialize)]
#[serde(default)]
struct HubEntry {
    #[serde(flatten)]
    entry: CatalogEntry,
    #[serde(deserialize_with = "null_default")]
    siblings: Vec<Sibling>,
    config: Value,
    #[serde(rename = "cardData")]
    card: Value,
    #[serde(deserialize_with = "null_default")]
    sha: String,
    #[serde(rename = "lastModified", deserialize_with = "null_default")]
    last_modified: String,
}
#[derive(Clone, Deserialize)]
struct Sibling {
    rfilename: String,
    #[serde(default)]
    size: Option<u64>,
}
#[derive(Deserialize)]
struct Refs {
    branches: Vec<Branch>,
    #[serde(default, deserialize_with = "null_default")]
    tags: Vec<Branch>,
}
#[derive(Deserialize)]
struct Branch {
    name: String,
}

fn explicit_core(item: &HubEntry) -> bool {
    item.entry
        .tags
        .iter()
        .any(|tag| matches!(tag.as_str(), "flare-runtime-core" | "flare-runtime-package"))
        || matches!(
            item.config["model_type"].as_str(),
            Some("flare-runtime-core" | "flare-runtime-package")
        )
}
fn prepared_layout(item: &HubEntry) -> bool {
    item.siblings
        .iter()
        .any(|s| s.rfilename == "model.safetensors")
        && item.siblings.iter().any(|s| {
            s.rfilename.starts_with("deployments/") && s.rfilename.ends_with(".safetensors")
        })
}
fn bounded(mut value: String) -> String {
    if value.len() > 512 {
        let mut end = 512;
        while !value.is_char_boundary(end) {
            end -= 1;
        }
        value.truncate(end);
    }
    value
}
fn strings(value: &Value) -> String {
    bounded(match value {
        Value::String(value) => value.clone(),
        Value::Array(values) => values
            .iter()
            .filter_map(Value::as_str)
            .collect::<Vec<_>>()
            .join(", "),
        _ => String::new(),
    })
}
fn apply_config(entry: &mut CatalogEntry, config: &Value) {
    if let Some(context) = config["flare"]["serving_context"]
        .as_u64()
        .filter(|n| *n > 0)
    {
        entry.context_tokens = Some(context);
    }
    // Packed safetensors element counts do not measure logical model parameters.
    if let Some(parameters) = config["flare"]["parameter_count"]
        .as_u64()
        .or_else(|| config["num_parameters"].as_u64())
        .filter(|n| *n > 0)
    {
        entry.parameter_count = Some(parameters);
    }
    let method = config["quantization_config"]["quant_method"]
        .as_str()
        .or_else(|| config["text_config"]["quantization_config"]["quant_method"].as_str());
    if entry.quantization.is_empty() {
        if let Some(method) = method.filter(|method| {
            matches!(
                *method,
                "nvfp4" | "mxfp4" | "mxfp8" | "fp8" | "int8" | "int4"
            )
        }) {
            entry.quantization = method.to_ascii_uppercase();
        }
    }
}
fn published_metadata(item: &mut HubEntry) {
    if item.entry.author.is_empty() {
        item.entry.author = item
            .entry
            .id
            .split_once('/')
            .map_or("", |(owner, _)| owner)
            .into();
    }
    if item.entry.task.is_empty() {
        item.entry.task = strings(&item.card["pipeline_tag"]);
    }
    item.entry.author = bounded(std::mem::take(&mut item.entry.author));
    item.entry.task = bounded(std::mem::take(&mut item.entry.task));
    item.entry.license = strings(&item.card["license"]);
    if item.entry.license == "other" {
        let name = strings(&item.card["license_name"]);
        if !name.is_empty() {
            item.entry.license = name;
        }
    }
    item.entry.base_model = strings(&item.card["base_model"]);
    item.entry.parameter_count = item.card["parameter_count"].as_u64().filter(|n| *n > 0);
    let quantization: BTreeSet<_> = item
        .entry
        .tags
        .iter()
        .filter_map(|tag| {
            matches!(
                tag.as_str(),
                "nvfp4"
                    | "mxfp4"
                    | "mxfp8"
                    | "fp8"
                    | "int8"
                    | "int4"
                    | "exl2"
                    | "exl3"
                    | "awq"
                    | "gptq"
            )
            .then(|| tag.to_ascii_uppercase())
        })
        .collect();
    item.entry.quantization = quantization.into_iter().collect::<Vec<_>>().join(" / ");
    apply_config(&mut item.entry, &item.config);
}
fn repository_entry(id: &str) -> HubEntry {
    let mut item = HubEntry::default();
    item.entry.id = id.into();
    published_metadata(&mut item);
    item
}

fn candidates(
    entries: impl IntoIterator<Item = HubEntry>,
    query: &str,
    recommended: Option<&str>,
) -> Vec<HubEntry> {
    let query = query.trim().to_lowercase();
    let mut unique = BTreeMap::new();
    for mut item in entries {
        let Some((_, name)) = item.entry.id.split_once('/') else {
            continue;
        };
        let publisher = item
            .siblings
            .iter()
            .any(|file| file.rfilename == "publisher.json");
        let named_and_tagged = name.to_ascii_lowercase().contains("-flare")
            && item.entry.tags.iter().any(|tag| tag == "flare");
        if !(explicit_core(&item) || prepared_layout(&item) || publisher || named_and_tagged)
            || item.entry.id.len() > 512
            || (recommended != Some(item.entry.id.as_str())
                && !item.entry.id.to_lowercase().contains(&query))
            || !matches!(crate::hub::repository(&item.entry.id), Ok((_, None)))
        {
            continue;
        }
        published_metadata(&mut item);
        unique.entry(item.entry.id.clone()).or_insert(item);
    }
    // The desktop also displays its recommendation under a separate model
    // name. Enrich it first even when the Hub omits it from popular results.
    let recommendation =
        recommended.map(|id| unique.remove(id).unwrap_or_else(|| repository_entry(id)));
    let mut entries: Vec<_> = unique.into_values().collect();
    entries.sort_by(|a, b| {
        b.entry
            .downloads
            .cmp(&a.entry.downloads)
            .then_with(|| a.entry.id.cmp(&b.entry.id))
    });
    entries.truncate(50);
    if let Some(item) = recommendation {
        entries.insert(0, item);
    }
    entries
}
fn read<T: DeserializeOwned>(
    agent: &ureq::Agent,
    url: &str,
    limit: u64,
) -> crate::settings::Result<T> {
    let text = agent
        .get(url)
        .call()?
        .body_mut()
        .with_config()
        .limit(limit)
        .read_to_string()?;
    Ok(serde_json::from_str(&text)?)
}
fn fetch(agent: &ureq::Agent, tag_search: bool) -> crate::settings::Result<Vec<HubEntry>> {
    let mut url = url::Url::parse("https://huggingface.co/api/models")?;
    url.query_pairs_mut()
        .append_pair(if tag_search { "filter" } else { "search" }, "flare")
        .append_pair("full", "true")
        .append_pair("cardData", "true")
        .append_pair("limit", "500")
        .append_pair("sort", "downloads")
        .append_pair("direction", "-1");
    read(agent, url.as_str(), 4 * 1024 * 1024)
}
struct MetadataClient<'a> {
    agent: ureq::Agent,
    endpoint: &'a str,
    deadline: Instant,
    closing: Option<&'a AtomicBool>,
}

impl<'a> MetadataClient<'a> {
    fn new(timeout: Duration, closing: Option<&'a AtomicBool>) -> Self {
        Self {
            agent: ureq::Agent::config_builder()
                .timeout_global(Some(Duration::from_secs(2)))
                .build()
                .into(),
            endpoint: "https://huggingface.co",
            deadline: Instant::now() + timeout,
            closing,
        }
    }

    fn stopped(&self) -> bool {
        Instant::now() >= self.deadline
            || self
                .closing
                .is_some_and(|flag| flag.load(Ordering::Acquire))
    }

    fn optional<T: DeserializeOwned>(&self, path: &str, limit: u64) -> Option<T> {
        if self.stopped() {
            return None;
        }
        read(&self.agent, &format!("{}{path}", self.endpoint), limit).ok()
    }
}
fn branch_platform(name: &str) -> Option<&'static str> {
    flare_helios::core::naming::PLATFORMS
        .into_iter()
        .find(|platform| {
            name == *platform
                || name
                    .strip_prefix(platform)
                    .is_some_and(|suffix| suffix.starts_with('-'))
        })
}
fn revision_inventory(item: &HubEntry) -> Option<u64> {
    if item.siblings.is_empty() || crate::hub::validate_commit(&item.sha).is_err() {
        return None;
    }
    item.siblings
        .iter()
        .try_fold(0u64, |total, file| total.checked_add(file.size?))
}
#[derive(Clone, Copy)]
enum Lookup<'a> {
    Discover(Option<&'a str>),
    Recommendation(&'a str),
}

fn apply_refs(entry: &mut CatalogEntry, refs: Refs, lookup: Lookup<'_>) -> Option<(String, bool)> {
    let branches: BTreeSet<_> = refs
        .branches
        .into_iter()
        .chain(refs.tags)
        .map(|branch| branch.name)
        .filter(|name| name.len() <= 512 && branch_platform(name).is_some())
        .collect();
    let platforms: BTreeSet<_> = branches
        .iter()
        .filter_map(|name| branch_platform(name))
        .collect();
    entry.hardware = platforms
        .iter()
        .map(|name| name.to_ascii_uppercase())
        .collect::<Vec<_>>()
        .join(" / ");
    let fallback = branches.first()?;
    let hardware = match lookup {
        Lookup::Discover(hardware) => hardware,
        Lookup::Recommendation(target) => Some(target),
    };
    if let Some(target) = hardware.filter(|t| crate::hub::tp_revision_alias(t)) {
        if branches.contains(target) {
            return Some((target.to_owned(), true));
        }
        for alias in flare_helios::runtime_core::policy::hub_revision_fallbacks(target, 1) {
            if branches.contains(&alias) {
                return Some((alias, true));
            }
        }
        entry.published_build = PublishedBuild::Unavailable(if platforms.contains(target) {
            "No automatic download for this GPU"
        } else {
            "No build listed for this GPU"
        });
    }
    // Another revision can supply display metadata only.
    matches!(lookup, Lookup::Discover(_)).then(|| (fallback.clone(), false))
}

/// Group graph files by deployment within the selected core directory. A
/// pooled single-GPU deployment can share a revision with multi-GPU builds.
fn published_build(remote: &HubEntry) -> PublishedBuild {
    use PublishedBuild::*;
    if remote.siblings.is_empty() || crate::hub::validate_commit(&remote.sha).is_err() {
        return Unknown;
    }
    let files = remote.siblings.iter().map(|file| file.rfilename.clone());
    let Ok(primary) = crate::hub::choose_file(files, None) else {
        return Unavailable("Cannot select a unique core file");
    };
    // A configuration can describe just one of several deployments. A larger
    // tensor-parallel size alone cannot rule out a single-GPU alternative.
    let single_gpu = remote.config["flare"]["tensor_parallel"].as_u64() == Some(1);
    let mut ranks = BTreeMap::<&str, BTreeSet<u32>>::new();
    if let Some(directory) = primary
        .strip_suffix("model.safetensors")
        .filter(|path| path.is_empty() || path.ends_with('/'))
    {
        let prefix = format!("{directory}deployments/");
        for file in &remote.siblings {
            let Some(path) = file.rfilename.strip_prefix(&prefix) else {
                continue;
            };
            let Some((id, tail)) = path.split_once('/').filter(|(id, _)| !id.is_empty()) else {
                return Unknown;
            };
            let deployment = ranks.entry(id).or_default();
            let Some(rank) = tail.strip_suffix("/graphs.safetensors") else {
                continue;
            };
            let Some(index) = rank
                .strip_prefix("rank-")
                .and_then(|n| n.parse::<u32>().ok())
            else {
                return Unknown;
            };
            deployment.insert(index);
        }
    }
    if ranks.is_empty() {
        return if single_gpu { SingleGpu } else { Unknown };
    }
    if ranks
        .values()
        .any(|group| group.len() == 1 && group.contains(&0))
    {
        return SingleGpu;
    }
    if single_gpu
        || ranks
            .values()
            .any(|group| group.is_empty() || !group.iter().copied().eq(0..group.len() as u32))
    {
        return Unknown;
    }
    Unavailable("Only multi-GPU deployments listed")
}
fn apply_revision(entry: &mut CatalogEntry, revision: &str, remote: &HubEntry) {
    entry.revision = revision.into();
    entry.revision_bytes = revision_inventory(remote);
    entry.revision_commit = remote.sha.clone();
    entry.revision_updated_at = bounded(remote.last_modified.clone());
    apply_config(entry, &remote.config);
}
fn enrich(mut item: HubEntry, lookup: Lookup<'_>, client: &MetadataClient<'_>) -> CatalogEntry {
    let base = format!("/api/models/{}", item.entry.id);
    if item
        .siblings
        .iter()
        .any(|file| file.rfilename == "config.json")
    {
        let revision = if crate::hub::validate_commit(&item.sha).is_ok() {
            &item.sha
        } else {
            "main"
        };
        if let Some(config) = client.optional::<Value>(
            &format!("/{}/raw/{revision}/config.json", item.entry.id),
            64 * 1024,
        ) {
            item.config = config;
            apply_config(&mut item.entry, &item.config);
        }
    }
    if let Some(refs) = client.optional::<Refs>(&format!("{base}/refs"), 256 * 1024) {
        if let Some((revision, matches_target)) = apply_refs(&mut item.entry, refs, lookup) {
            let encoded: String =
                url::form_urlencoded::byte_serialize(revision.as_bytes()).collect();
            if let Some(mut remote) = client.optional::<HubEntry>(
                &format!("{base}/revision/{encoded}?blobs=true"),
                2 * 1024 * 1024,
            ) {
                apply_revision(&mut item.entry, &revision, &remote);
                if remote
                    .siblings
                    .iter()
                    .any(|file| file.rfilename == "config.json")
                    && crate::hub::validate_commit(&remote.sha).is_ok()
                {
                    if let Some(config) = client.optional::<Value>(
                        &format!("/{}/raw/{}/config.json", item.entry.id, remote.sha),
                        64 * 1024,
                    ) {
                        apply_config(&mut item.entry, &config);
                        remote.config = config;
                    }
                }
                if matches_target {
                    item.entry.published_build = published_build(&remote);
                }
            }
        }
    }
    item.entry
}

/// Check one prepared repository without searching the Hub or reading another
/// platform's inventory. Missing metadata leaves the recommendation hidden.
pub(crate) fn recommendation(
    id: &str,
    hardware: &str,
    closing: &AtomicBool,
) -> Option<CatalogEntry> {
    let entry = enrich(
        repository_entry(id),
        Lookup::Recommendation(hardware),
        &MetadataClient::new(Duration::from_secs(4), Some(closing)),
    );
    (!closing.load(Ordering::Acquire) && entry.published_build == PublishedBuild::SingleGpu)
        .then_some(entry)
}

/// Discover published core exports. Hub metadata never establishes trust or fit.
pub fn search(query: &str) -> crate::settings::Result<Vec<CatalogEntry>> {
    search_for_hardware(query, None)
}

/// Enrich at most 50 candidates on four workers. No enrichment request starts
/// after 12 seconds; an in-flight request has a two-second timeout.
/// If the requested branch is absent, another published platform branch supplies
/// display metadata only; `revision` records that branch without asserting fit.
pub fn search_for_hardware(
    query: &str,
    hardware: Option<&str>,
) -> crate::settings::Result<Vec<CatalogEntry>> {
    search_with_recommendation(query, hardware, None)
}

pub(crate) fn search_with_recommendation(
    query: &str,
    hardware: Option<&str>,
    recommended: Option<&str>,
) -> crate::settings::Result<Vec<CatalogEntry>> {
    let agent: ureq::Agent = ureq::Agent::config_builder()
        .timeout_global(Some(Duration::from_secs(20)))
        .build()
        .into();
    let (named, tagged) = std::thread::scope(|scope| {
        let named = scope.spawn(|| fetch(&agent, false));
        let tagged = fetch(&agent, true);
        (named.join(), tagged)
    });
    let named = named.map_err(|_| "Hugging Face discovery worker failed")?;
    let entries = match (named, tagged) {
        (Ok(named), Ok(tagged)) => candidates(named.into_iter().chain(tagged), query, recommended),
        (Ok(entries), Err(_)) | (Err(_), Ok(entries)) => candidates(entries, query, recommended),
        (Err(error), Err(_)) => return Err(error),
    };
    let slots: Vec<_> = entries
        .iter()
        .map(|item| Mutex::new(item.entry.clone()))
        .collect();
    let cursor = AtomicUsize::new(0);
    let client = MetadataClient::new(Duration::from_secs(12), None);
    std::thread::scope(|scope| {
        for _ in 0..4 {
            scope.spawn(|| {
                loop {
                    if client.stopped() {
                        break;
                    }
                    let index = cursor.fetch_add(1, Ordering::Relaxed);
                    let Some(item) = entries.get(index) else {
                        break;
                    };
                    *slots[index].lock().unwrap_or_else(|e| e.into_inner()) =
                        enrich(item.clone(), Lookup::Discover(hardware), &client);
                }
            });
        }
    });
    Ok(slots
        .into_iter()
        .map(|slot| slot.into_inner().unwrap_or_else(|e| e.into_inner()))
        .collect())
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;
    fn item(value: Value) -> HubEntry {
        serde_json::from_value(value).unwrap()
    }
    #[test]
    fn null_optional_fields_preserve_valid_repository_metadata() {
        let mut value = item(
            json!({"id":"author/core","author":null,"pipeline_tag":null,"downloads":null,"tags":null,"siblings":null,"sha":null,"lastModified":null,"cardData":null,"config":null}),
        );
        published_metadata(&mut value);
        assert_eq!(value.entry.author, "author");
        assert!(value.entry.task.is_empty());
        assert!(value.entry.tags.is_empty());
        assert_eq!(value.entry.downloads, 0);
        assert!(value.last_modified.is_empty());
    }
    #[test]
    fn published_metadata_never_infers_context_parameters_or_precision_from_names() {
        let mut value = item(
            json!({"id":"author/27B-NVFP4-1M","pipeline_tag":"text-generation","tags":["nvfp4","mxfp8"],"cardData":{"license":"other","license_name":"lil-license-1.0","base_model":"upstream/model"},"config":{"max_position_embeddings":1048576},"safetensors":{"total":123}}),
        );
        published_metadata(&mut value);
        assert_eq!(value.entry.task, "text-generation");
        assert_eq!(value.entry.license, "lil-license-1.0");
        assert_eq!(value.entry.base_model, "upstream/model");
        assert_eq!(value.entry.quantization, "MXFP8 / NVFP4");
        assert_eq!(value.entry.context_tokens, None);
        assert_eq!(value.entry.parameter_count, None);
        apply_config(
            &mut value.entry,
            &json!({"flare":{"serving_context":1048576,"parameter_count":27000000000u64},"quantization_config":{"quant_method":"compressed-tensors"}}),
        );
        assert_eq!(value.entry.context_tokens, Some(1048576));
        assert_eq!(value.entry.parameter_count, Some(27000000000));
        assert_eq!(value.entry.quantization, "MXFP8 / NVFP4");
        let mut unknown = item(
            json!({"id":"a/NVFP4-27B-1M","config":{"quantization_config":{"quant_method":"modelopt"}}}),
        );
        published_metadata(&mut unknown);
        assert!(unknown.entry.quantization.is_empty());
        assert_eq!(unknown.entry.context_tokens, None);
        assert_eq!(unknown.entry.parameter_count, None);
    }
    #[test]
    fn revision_inventory_sums_all_files_not_repository_storage_or_one_deployment() {
        let mut value = item(
            json!({"sha":"1".repeat(40),"usedStorage":999999,"siblings":[{"rfilename":"README.md","size":13},{"rfilename":"model.safetensors","size":100},{"rfilename":"deployments/tp1/data.safetensors","size":20},{"rfilename":"deployments/tp8/data.safetensors","size":30}]}),
        );
        assert_eq!(revision_inventory(&value), Some(163));
        value.siblings[0].size = None;
        assert_eq!(revision_inventory(&value), None);
        value.siblings[0].size = Some(u64::MAX);
        assert_eq!(revision_inventory(&value), None);
        value.siblings[0].size = Some(13);
        value.sha = "invalid".into();
        assert_eq!(revision_inventory(&value), None);
    }
    fn refs(names: &[&str]) -> Refs {
        serde_json::from_value(json!({"branches": names.iter()
            .map(|name| json!({"name": name})).collect::<Vec<_>>()}))
        .unwrap()
    }

    #[test]
    fn only_downloadable_revisions_supply_build_hints() {
        let mut entry = CatalogEntry::default();
        assert_eq!(
            apply_refs(
                &mut entry,
                refs(&["gb10", "gb202-tp1", "gb202"]),
                Lookup::Discover(Some("gb202"))
            ),
            Some(("gb202".into(), true))
        );
        assert_eq!(entry.hardware, "GB10 / GB202");
        let tagged = serde_json::from_value(json!({
            "branches":[{"name":"gb202-tp8"}], "tags":[{"name":"gb202-tp1"}]
        }))
        .unwrap();
        assert_eq!(
            apply_refs(&mut entry, tagged, Lookup::Discover(Some("gb202"))),
            Some(("gb202-tp1".into(), true))
        );
        assert_eq!(entry.published_build, PublishedBuild::Unknown);
        for (target, published) in [
            ("gb202", "gb202-tp8"),
            ("gb202", "gb202-tp1-custom"),
            ("ad102", "ad102-tp2"),
            ("ga102", "ga102-tp8"),
            ("gb10", "gb100-tp1"),
            ("gb10", "gb10b"),
        ] {
            let mut entry = CatalogEntry::default();
            assert_eq!(
                apply_refs(
                    &mut entry,
                    refs(&[published]),
                    Lookup::Discover(Some(target))
                ),
                Some((published.into(), false))
            );
            assert!(matches!(
                entry.published_build,
                PublishedBuild::Unavailable(_)
            ));
        }
    }

    #[test]
    fn exact_platform_and_tp1_alias_match_download_rules_across_platforms() {
        for target in flare_helios::core::naming::PLATFORMS {
            for published in flare_helios::core::naming::PLATFORMS {
                for suffix in ["", "-tp1", "-tp8"] {
                    let name = format!("{published}{suffix}");
                    let mut entry = CatalogEntry::default();
                    let (revision, matched) =
                        apply_refs(&mut entry, refs(&[&name]), Lookup::Discover(Some(target)))
                            .unwrap();
                    let expected = target == published && (suffix.is_empty() || suffix == "-tp1");
                    assert_eq!(entry.hardware, published.to_ascii_uppercase());
                    assert_eq!(revision, name);
                    assert_eq!(matched, expected, "{target} and {name}");
                    let mut recommendation = CatalogEntry::default();
                    let selected = apply_refs(
                        &mut recommendation,
                        refs(&[&name]),
                        Lookup::Recommendation(target),
                    );
                    assert_eq!(selected, expected.then(|| (name.clone(), true)));
                    assert_eq!(recommendation.published_build, entry.published_build);
                    assert_eq!(
                        matches!(entry.published_build, PublishedBuild::Unavailable(_)),
                        !expected
                    );
                }
            }
        }
    }

    #[test]
    fn missing_platform_information_keeps_the_build_status_unknown() {
        for names in [vec![], vec!["main"], vec!["gb10unrelated", "custom-build"]] {
            let mut entry = CatalogEntry::default();
            assert_eq!(
                apply_refs(&mut entry, refs(&names), Lookup::Recommendation("gb10")),
                None
            );
            assert_eq!(entry.published_build, PublishedBuild::Unknown);
        }
        for target in [None, Some("unknown")] {
            let mut entry = CatalogEntry::default();
            assert_eq!(
                apply_refs(
                    &mut entry,
                    refs(&["gb202", "gb10"]),
                    Lookup::Discover(target)
                ),
                Some(("gb10".into(), false))
            );
            assert_eq!(entry.published_build, PublishedBuild::Unknown);
        }
        let unverified = item(json!({"hardware":"GB202", "published_build":"SingleGpu"}));
        assert_eq!(unverified.entry.published_build, PublishedBuild::Unknown);
    }

    fn revision(files: &[&str]) -> HubEntry {
        item(json!({"sha":"1".repeat(40),"siblings":files.iter()
            .map(|name| json!({"rfilename":name})).collect::<Vec<_>>()}))
    }

    #[test]
    fn single_gpu_offload_remains_visible_alongside_larger_deployments() {
        let mut remote = revision(&[
            "model.safetensors",
            "weights/layer-000.safetensors",
            "deployments/gb202-tp2/rank-0/graphs.safetensors",
            "deployments/gb202-tp2/rank-1/graphs.safetensors",
            "deployments/gb202-tp1-pool/rank-0/graphs.safetensors",
            "deployments/gb202-tp1-pool/rank-0/extents-experts-dir.safetensors",
        ]);
        remote.config = json!({"flare":{"tensor_parallel":2}});
        for file in &mut remote.siblings {
            file.size = Some(128 << 30);
        }
        assert_eq!(revision_inventory(&remote), Some(768 << 30));
        assert_eq!(published_build(&remote), PublishedBuild::SingleGpu);
        remote.siblings.reverse();
        assert_eq!(published_build(&remote), PublishedBuild::SingleGpu);
    }

    #[test]
    fn only_complete_multi_gpu_layouts_exclude_a_selected_core() {
        let mut remote = revision(&[
            "folder/model.safetensors",
            "folder/deployments/opaque/rank-0/graphs.safetensors",
            "folder/deployments/opaque/rank-1/graphs.safetensors",
            "deployments/unrelated/rank-0/graphs.safetensors",
        ]);
        assert_eq!(
            published_build(&remote),
            PublishedBuild::Unavailable("Only multi-GPU deployments listed")
        );
        remote.config = json!({"flare":{"tensor_parallel":1}});
        assert_eq!(published_build(&remote), PublishedBuild::Unknown);
        remote.config = Value::Null;
        remote.siblings[2].rfilename = "folder/deployments/opaque/rank-2/graphs.safetensors".into();
        assert_eq!(published_build(&remote), PublishedBuild::Unknown);
        remote.siblings[2].rfilename = "folder/deployments/opaque/rank-1/graphs.safetensors".into();
        remote.siblings[3].rfilename = "folder/deployments/pool/rank-0/kernels.safetensors".into();
        assert_eq!(published_build(&remote), PublishedBuild::Unknown);
        remote.sha.clear();
        assert_eq!(published_build(&remote), PublishedBuild::Unknown);
    }

    #[test]
    fn primary_selection_handles_packed_cores_companions_and_missing_inventories() {
        for files in [
            vec!["README.md"],
            vec!["first.safetensors", "second.safetensors"],
        ] {
            assert!(matches!(
                published_build(&revision(&files)),
                PublishedBuild::Unavailable(_)
            ));
        }
        assert_eq!(published_build(&revision(&[])), PublishedBuild::Unknown);
        let blob = format!("{}.safetensors", "a".repeat(64));
        let mut packed = revision(&[
            "large-tp8.safetensors",
            "large-data-01-of-02.safetensors",
            &blob,
        ]);
        assert_eq!(published_build(&packed), PublishedBuild::Unknown);
        packed.config = json!({"flare":{"tensor_parallel":8}});
        assert_eq!(published_build(&packed), PublishedBuild::Unknown);
        packed.config = json!({"flare":{"tensor_parallel":1}});
        assert_eq!(published_build(&packed), PublishedBuild::SingleGpu);
        packed.sha = "bad".into();
        assert_eq!(published_build(&packed), PublishedBuild::Unknown);
    }
    #[test]
    fn update_time_belongs_to_the_resolved_build_revision() {
        let mut repository = item(json!({
            "id": "author/core",
            "lastModified": "2026-11-09T03:41:33.000Z"
        }));
        assert!(repository.entry.revision_updated_at.is_empty());
        let remote = item(json!({
            "sha": "1".repeat(40),
            "lastModified": "2026-11-05T18:06:29.000Z",
            "siblings": [{"rfilename": "model.safetensors", "size": 123}]
        }));
        apply_revision(&mut repository.entry, "gb10", &remote);
        assert_eq!(repository.entry.revision, "gb10");
        assert_eq!(repository.entry.revision_commit, "1".repeat(40));
        assert_eq!(repository.entry.revision_bytes, Some(123));
        assert_eq!(
            repository.entry.revision_updated_at,
            "2026-11-05T18:06:29.000Z"
        );
        for missing in [json!({}), json!({"lastModified": null})] {
            apply_revision(&mut repository.entry, "gb202", &item(missing));
            assert_eq!(repository.entry.revision, "gb202");
            assert!(repository.entry.revision_updated_at.is_empty());
        }
    }
    #[test]
    fn closing_during_a_recommendation_stops_the_next_request() {
        use std::{
            io::{ErrorKind, Write},
            net::TcpListener,
            thread,
        };

        let responses = [
            (
                "/api/models/a/core/refs",
                json!({"branches": [{"name": "gb10"}]}),
            ),
            (
                "/api/models/a/core/revision/gb10?blobs=true",
                json!({
                    "sha": "1".repeat(40), "siblings": [{"rfilename": "config.json"}]
                }),
            ),
        ];
        for stop_after in 1..=responses.len() {
            let listener = TcpListener::bind("127.0.0.1:0").unwrap();
            listener.set_nonblocking(true).unwrap();
            let endpoint = format!("http://{}", listener.local_addr().unwrap());
            let closing = AtomicBool::new(false);
            let client = MetadataClient {
                endpoint: &endpoint,
                ..MetadataClient::new(Duration::from_secs(4), Some(&closing))
            };
            thread::scope(|scope| {
                let lookup = scope.spawn(|| {
                    enrich(
                        repository_entry("a/core"),
                        Lookup::Recommendation("gb10"),
                        &client,
                    )
                });
                for (index, (path, body)) in responses.iter().take(stop_after).enumerate() {
                    let mut socket = loop {
                        match listener.accept() {
                            Ok((socket, _)) => break socket,
                            Err(e) if e.kind() == ErrorKind::WouldBlock => {
                                assert!(!lookup.is_finished(), "expected GET {path}");
                                thread::sleep(Duration::from_millis(1));
                            }
                            Err(e) => panic!("expected GET {path}: {e}"),
                        }
                    };
                    let (requested, _, _) =
                        crate::hub::tests::read_http_request(&mut socket).unwrap();
                    assert_eq!(requested, *path);
                    if index + 1 == stop_after {
                        closing.store(true, Ordering::Release);
                    }
                    let body = body.to_string();
                    write!(
                        socket,
                        "HTTP/1.1 200 OK\r\nConnection: close\r\nContent-Length: {}\r\n\r\n{body}",
                        body.len()
                    )
                    .unwrap();
                }
                let entry = lookup.join().unwrap();
                assert_eq!(entry.hardware, "GB10");
                assert_eq!(entry.revision == "gb10", stop_after == 2);
                assert_eq!(listener.accept().unwrap_err().kind(), ErrorKind::WouldBlock);
            });
        }
    }
    #[test]
    fn optional_enrichment_failure_preserves_legacy_candidates() {
        let values = vec![item(
            json!({"id":"a/Qwen-FLARE","siblings":[{"rfilename":"publisher.json"}],"tags":["nvfp4"],"lastModified":"2026-11-09T03:41:33.000Z","cardData":{"license":"mit"}}),
        )];
        let mut found = candidates(values, " QWEN ", None);
        assert_eq!(found.len(), 1);
        let result = enrich(
            found.remove(0),
            Lookup::Discover(Some("gb10")),
            &MetadataClient::new(Duration::ZERO, None),
        );
        assert_eq!(result.author, "a");
        assert_eq!(result.license, "mit");
        assert_eq!(result.quantization, "NVFP4");
        assert_eq!(result.revision_bytes, None);
        assert!(result.revision_updated_at.is_empty());
        assert_eq!(result.published_build, PublishedBuild::Unknown);
    }
    #[test]
    fn recommendation_gets_one_lookup_even_outside_the_popular_results() {
        let recommended = "publisher/prepared";
        let popular = (1..=55).map(|i| {
            item(json!({
                "id":format!("author/core-{i}"), "tags":["flare-runtime-core"], "downloads":i
            }))
        });
        let entries = candidates(popular, "", Some(recommended));
        assert_eq!(entries.len(), 51);
        assert_eq!(entries[0].entry.id, recommended);
        assert_eq!(entries[0].entry.author, "publisher");
        assert_eq!(entries[1].entry.downloads, 55);
        let listed = item(json!({
            "id":recommended, "tags":["flare-runtime-core"], "cardData":{"license":"mit"}
        }));
        let entries = candidates([listed.clone(), listed], "display alias", Some(recommended));
        assert_eq!(entries.len(), 1);
        assert_eq!(entries[0].entry.license, "mit");
    }

    #[test]
    fn query_deduplicates_sorts_and_rejects_generic_tag_matches() {
        let found = candidates(
            vec![
                item(json!({"id":"a/CORE","tags":["flare-runtime-package"],"downloads":3})),
                item(json!({"id":"a/CORE","tags":["flare-runtime-package"],"downloads":3})),
                item(json!({"id":"b/core","tags":["flare-runtime-core"],"downloads":5})),
                item(json!({"id":"a/core@main","tags":["flare-runtime-core"]})),
                item(json!({"id":"a/solar-forecaster","tags":["flare"]})),
                item(json!({"id":"a/Flare-TTS","tags":["flare"]})),
            ],
            "core",
            None,
        );
        assert_eq!(found.len(), 2);
        assert_eq!(found[0].entry.id, "b/core");
        assert_eq!(found[1].entry.id, "a/CORE");
    }
}
