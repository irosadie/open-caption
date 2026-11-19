use std::collections::{HashMap, HashSet};

use parking_lot::Mutex;

use crate::domain::{
    SpeakerConfidence, SpeakerSource, SpeakerSummary, LOCAL_SELF_COLOR, LOCAL_SELF_ID,
    SPEAKER_COLORS,
};

#[derive(Debug, Clone)]
pub struct SpeakerProfile {
    pub speaker_id: String,
    pub label: String,
    pub color: String,
    pub centroid: Option<Vec<f32>>,
    pub count: usize,
    pub locked: bool,
    pub source: SpeakerSource,
    pub provisional: bool,
}

#[derive(Debug, Clone)]
pub struct SpeakerAssignment {
    pub speaker_id: String,
    pub speaker_label: String,
    pub speaker_source: SpeakerSource,
    pub speaker_confidence: SpeakerConfidence,
    pub color: String,
    pub embedding: Option<Vec<f32>>,
}

#[derive(Debug, Clone)]
pub struct TurnSplitProposal {
    pub split_rel_sec: f64,
    pub first_embedding: Vec<f32>,
    pub second_embedding: Vec<f32>,
}

#[derive(Debug, Clone)]
pub struct ReclusterRecord {
    pub item_id: u64,
    pub embedding: Option<Vec<f32>>,
    pub speaker_id: Option<String>,
    pub confidence: SpeakerConfidence,
    pub locked: bool,
}

#[derive(Debug, Clone)]
pub struct TrackerConfig {
    pub min_new_speaker_sec: f64,
    pub cluster_threshold: f64,
    pub short_attach_threshold: f64,
    pub ema_alpha: f32,
    pub turn_change_threshold: f64,
    pub turn_margin_threshold: f64,
    pub recluster_threshold: f64,
}

impl Default for TrackerConfig {
    fn default() -> Self {
        Self {
            min_new_speaker_sec: 1.2,
            cluster_threshold: 0.62,
            short_attach_threshold: 0.48,
            ema_alpha: 0.20,
            turn_change_threshold: 0.50,
            turn_margin_threshold: 0.12,
            recluster_threshold: 0.60,
        }
    }
}

pub fn l2_normalize(vec: &[f32]) -> Vec<f32> {
    let norm = vec.iter().map(|&x| (x as f64) * (x as f64)).sum::<f64>().sqrt();
    if norm <= 1e-8 {
        return vec.to_vec();
    }
    let inv = (1.0 / norm) as f32;
    vec.iter().map(|&x| x * inv).collect()
}

pub fn cosine_similarity(a: &[f32], b: &[f32]) -> f64 {
    if a.len() != b.len() || a.is_empty() {
        return 0.0;
    }
    let mut dot = 0.0f64;
    let mut na = 0.0f64;
    let mut nb = 0.0f64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        let xf = x as f64;
        let yf = y as f64;
        dot += xf * yf;
        na += xf * xf;
        nb += yf * yf;
    }
    let na = na.sqrt();
    let nb = nb.sqrt();
    if na <= 1e-8 || nb <= 1e-8 {
        0.0
    } else {
        dot / (na * nb)
    }
}

fn mean_normalized(vecs: &[&[f32]]) -> Vec<f32> {
    if vecs.is_empty() {
        return Vec::new();
    }
    let dim = vecs[0].len();
    let mut acc = vec![0.0f64; dim];
    for v in vecs {
        for (i, &val) in v.iter().enumerate() {
            acc[i] += val as f64;
        }
    }
    let inv = 1.0 / (vecs.len() as f64);
    let raw: Vec<f32> = acc.into_iter().map(|x| (x * inv) as f32).collect();
    l2_normalize(&raw)
}

pub struct OnlineSpeakerTracker {
    config: TrackerConfig,
    inner: Mutex<TrackerInner>,
}

struct TrackerInner {
    profiles: HashMap<String, SpeakerProfile>,
    order: Vec<String>,
    speaker_seq: usize,
    last_remote_id: Option<String>,
}

impl OnlineSpeakerTracker {
    pub fn new(config: TrackerConfig) -> Self {
        Self {
            config,
            inner: Mutex::new(TrackerInner {
                profiles: HashMap::new(),
                order: Vec::new(),
                speaker_seq: 0,
                last_remote_id: None,
            }),
        }
    }

    pub fn config(&self) -> &TrackerConfig {
        &self.config
    }

    pub fn reset(&self) {
        let mut inner = self.inner.lock();
        inner.profiles.clear();
        inner.order.clear();
        inner.speaker_seq = 0;
        inner.last_remote_id = None;
    }

    fn next_color(idx: usize) -> String {
        SPEAKER_COLORS[idx % SPEAKER_COLORS.len()].to_string()
    }

    fn ensure_local_self(inner: &mut TrackerInner) -> SpeakerProfile {
        if let Some(prof) = inner.profiles.get(LOCAL_SELF_ID) {
            return prof.clone();
        }
        let prof = SpeakerProfile {
            speaker_id: LOCAL_SELF_ID.to_string(),
            label: "Saya".to_string(),
            color: LOCAL_SELF_COLOR.to_string(),
            centroid: None,
            count: 0,
            locked: true,
            source: SpeakerSource::Mic,
            provisional: false,
        };
        inner.profiles.insert(LOCAL_SELF_ID.to_string(), prof.clone());
        inner.order.push(LOCAL_SELF_ID.to_string());
        prof
    }

    fn create_remote(inner: &mut TrackerInner, centroid: Option<Vec<f32>>, provisional: bool) -> SpeakerProfile {
        inner.speaker_seq += 1;
        let id = format!("speaker_{}", inner.speaker_seq);
        let prof = SpeakerProfile {
            speaker_id: id.clone(),
            label: format!("Speaker {}", inner.speaker_seq),
            color: Self::next_color(inner.speaker_seq - 1),
            centroid: centroid.map(|v| l2_normalize(&v)),
            count: 1,
            locked: false,
            source: SpeakerSource::Voice,
            provisional,
        };
        inner.profiles.insert(id.clone(), prof.clone());
        inner.order.push(id);
        prof
    }

    pub fn assign_mic(&self) -> SpeakerAssignment {
        let mut inner = self.inner.lock();
        Self::ensure_local_self(&mut inner);
        let prof = inner.profiles.get_mut(LOCAL_SELF_ID).unwrap();
        prof.count += 1;
        SpeakerAssignment {
            speaker_id: prof.speaker_id.clone(),
            speaker_label: prof.label.clone(),
            speaker_source: SpeakerSource::Mic,
            speaker_confidence: SpeakerConfidence::High,
            color: prof.color.clone(),
            embedding: None,
        }
    }

    fn best_remote_match<'a>(inner: &'a TrackerInner, emb: &[f32]) -> Option<(String, f64)> {
        let mut best: Option<(String, f64)> = None;
        for (pid, prof) in &inner.profiles {
            if pid == LOCAL_SELF_ID {
                continue;
            }
            let Some(centroid) = &prof.centroid else {
                continue;
            };
            let sim = cosine_similarity(emb, centroid);
            if best.as_ref().is_none_or(|(_, b)| sim > *b) {
                best = Some((pid.clone(), sim));
            }
        }
        best
    }

    pub fn assign_embedding(&self, embedding: &[f32], duration_sec: f64) -> SpeakerAssignment {
        let emb = l2_normalize(embedding);
        let mut inner = self.inner.lock();
        let best = Self::best_remote_match(&inner, &emb);

        // Short-utterance guard (< min_new_speaker_sec): avoid spawning spurious Speaker N
        if duration_sec < self.config.min_new_speaker_sec {
            if let Some((best_id, best_sim)) = best {
                if best_sim >= self.config.short_attach_threshold {
                    let conf = if best_sim >= self.config.cluster_threshold {
                        SpeakerConfidence::Medium
                    } else {
                        SpeakerConfidence::Low
                    };
                    let prof = inner.profiles.get_mut(&best_id).unwrap();
                    if best_sim >= self.config.cluster_threshold
                        && let Some(c) = prof.centroid.as_ref()
                    {
                        let updated: Vec<f32> = c
                            .iter()
                            .zip(emb.iter())
                            .map(|(&a, &b)| 0.92 * a + 0.08 * b)
                            .collect();
                        prof.centroid = Some(l2_normalize(&updated));
                    }
                    prof.count += 1;
                    let res = SpeakerAssignment {
                        speaker_id: prof.speaker_id.clone(),
                        speaker_label: prof.label.clone(),
                        speaker_source: SpeakerSource::Voice,
                        speaker_confidence: conf,
                        color: prof.color.clone(),
                        embedding: Some(emb),
                    };
                    inner.last_remote_id = Some(best_id);
                    return res;
                }
            }

            if let Some(prev_id) = inner.last_remote_id.clone()
                && let Some(fallback) = inner.profiles.get_mut(&prev_id)
            {
                fallback.count += 1;
                return SpeakerAssignment {
                    speaker_id: fallback.speaker_id.clone(),
                    speaker_label: fallback.label.clone(),
                    speaker_source: SpeakerSource::Voice,
                    speaker_confidence: SpeakerConfidence::Low,
                    color: fallback.color.clone(),
                    embedding: Some(emb),
                };
            }

            let prov = Self::create_remote(&mut inner, None, true);
            inner.last_remote_id = Some(prov.speaker_id.clone());
            return SpeakerAssignment {
                speaker_id: prov.speaker_id,
                speaker_label: prov.label,
                speaker_source: SpeakerSource::Voice,
                speaker_confidence: SpeakerConfidence::Low,
                color: prov.color,
                embedding: Some(emb),
            };
        }

        // Full utterance (>= min_new_speaker_sec)
        let prov_id = inner
            .order
            .iter()
            .find(|pid| {
                pid.as_str() != LOCAL_SELF_ID
                    && inner.profiles.get(*pid).is_some_and(|p| p.centroid.is_none())
            })
            .cloned();

        if best.is_none()
            && let Some(pid) = prov_id
        {
            let prof = inner.profiles.get_mut(&pid).unwrap();
            prof.centroid = Some(emb.clone());
            prof.provisional = false;
            prof.count += 1;
            let res = SpeakerAssignment {
                speaker_id: prof.speaker_id.clone(),
                speaker_label: prof.label.clone(),
                speaker_source: SpeakerSource::Voice,
                speaker_confidence: SpeakerConfidence::High,
                color: prof.color.clone(),
                embedding: Some(emb),
            };
            inner.last_remote_id = Some(pid);
            return res;
        }

        if let Some((best_id, best_sim)) = best
            && best_sim >= self.config.cluster_threshold
        {
            let alpha = self.config.ema_alpha;
            let prof = inner.profiles.get_mut(&best_id).unwrap();
            if let Some(c) = prof.centroid.as_ref() {
                let updated: Vec<f32> = c
                    .iter()
                    .zip(emb.iter())
                    .map(|(&a, &b)| (1.0 - alpha) * a + alpha * b)
                    .collect();
                prof.centroid = Some(l2_normalize(&updated));
            }
            prof.count += 1;
            let conf = if best_sim >= 0.72 {
                SpeakerConfidence::High
            } else {
                SpeakerConfidence::Medium
            };
            let res = SpeakerAssignment {
                speaker_id: prof.speaker_id.clone(),
                speaker_label: prof.label.clone(),
                speaker_source: SpeakerSource::Voice,
                speaker_confidence: conf,
                color: prof.color.clone(),
                embedding: Some(emb),
            };
            inner.last_remote_id = Some(best_id);
            return res;
        }

        let created = Self::create_remote(&mut inner, Some(emb.clone()), false);
        inner.last_remote_id = Some(created.speaker_id.clone());
        SpeakerAssignment {
            speaker_id: created.speaker_id,
            speaker_label: created.label,
            speaker_source: SpeakerSource::Voice,
            speaker_confidence: SpeakerConfidence::High,
            color: created.color,
            embedding: Some(emb),
        }
    }

    pub fn detect_turn_change(&self, windows: &[(f64, f64, Vec<f32>)]) -> Option<TurnSplitProposal> {
        if windows.len() < 2 {
            return None;
        }
        let centroids: Vec<(String, Vec<f32>)> = {
            let inner = self.inner.lock();
            inner
                .profiles
                .iter()
                .filter_map(|(pid, p)| {
                    if pid != LOCAL_SELF_ID {
                        p.centroid.as_ref().map(|c| (pid.clone(), c.clone()))
                    } else {
                        None
                    }
                })
                .collect()
        };

        let mut best_proposal: Option<TurnSplitProposal> = None;
        let mut best_score = -1.0f64;

        for idx in 0..(windows.len() - 1) {
            let (s0, e0, ref v0) = windows[idx];
            let (s1, e1, ref v1) = windows[idx + 1];
            let pair_sim = cosine_similarity(v0, v1);
            if pair_sim >= self.config.turn_change_threshold {
                continue;
            }
            let split_rel = ((s0 + e0) / 2.0 + (s1 + e1) / 2.0) / 2.0;
            let first_refs: Vec<&[f32]> = windows[..=idx].iter().map(|w| w.2.as_slice()).collect();
            let second_refs: Vec<&[f32]> = windows[(idx + 1)..].iter().map(|w| w.2.as_slice()).collect();
            let first_vec = mean_normalized(&first_refs);
            let second_vec = mean_normalized(&second_refs);

            if centroids.len() >= 2 {
                let mut scores0: Vec<(&str, f64)> = centroids
                    .iter()
                    .map(|(pid, c)| (pid.as_str(), cosine_similarity(&first_vec, c)))
                    .collect();
                let mut scores1: Vec<(&str, f64)> = centroids
                    .iter()
                    .map(|(pid, c)| (pid.as_str(), cosine_similarity(&second_vec, c)))
                    .collect();
                scores0.sort_by(|a, b| b.1.total_cmp(&a.1));
                scores1.sort_by(|a, b| b.1.total_cmp(&a.1));

                let (pid0, sim0) = scores0[0];
                let (pid1, sim1) = scores1[0];
                if pid0 != pid1
                    && sim0 >= self.config.short_attach_threshold
                    && sim1 >= self.config.short_attach_threshold
                {
                    let c0 = &centroids.iter().find(|(id, _)| id == pid0).unwrap().1;
                    let c1 = &centroids.iter().find(|(id, _)| id == pid1).unwrap().1;
                    let margin0 = sim0 - cosine_similarity(&first_vec, c1);
                    let margin1 = sim1 - cosine_similarity(&second_vec, c0);
                    if margin0 >= self.config.turn_margin_threshold
                        && margin1 >= self.config.turn_margin_threshold
                    {
                        let score = (1.0 - pair_sim) + margin0.min(margin1);
                        if score > best_score {
                            best_score = score;
                            best_proposal = Some(TurnSplitProposal {
                                split_rel_sec: split_rel,
                                first_embedding: first_vec,
                                second_embedding: second_vec,
                            });
                        }
                    }
                }
            } else if centroids.len() == 1 {
                let (_, ref only_c) = centroids[0];
                let sim0 = cosine_similarity(&first_vec, only_c);
                let sim1 = cosine_similarity(&second_vec, only_c);
                if pair_sim < self.config.turn_change_threshold - 0.05
                    && (sim0 - sim1).abs() >= self.config.turn_margin_threshold.max(0.16)
                    && sim0.max(sim1) >= self.config.cluster_threshold
                {
                    let score = (1.0 - pair_sim) + (sim0 - sim1).abs();
                    if score > best_score {
                        best_score = score;
                        best_proposal = Some(TurnSplitProposal {
                            split_rel_sec: split_rel,
                            first_embedding: first_vec,
                            second_embedding: second_vec,
                        });
                    }
                }
            } else {
                let inter_half = cosine_similarity(&first_vec, &second_vec);
                if inter_half < self.config.turn_change_threshold - 0.08 {
                    let score = 1.0 - inter_half;
                    if score > best_score {
                        best_score = score;
                        best_proposal = Some(TurnSplitProposal {
                            split_rel_sec: split_rel,
                            first_embedding: first_vec,
                            second_embedding: second_vec,
                        });
                    }
                }
            }
        }

        best_proposal
    }

    /// Average-linkage Agglomerative Hierarchical Clustering (cosine distance) in pure Rust.
    pub fn recluster_session(
        &self,
        records: &[ReclusterRecord],
    ) -> HashMap<u64, (String, String, SpeakerConfidence)> {
        let eligible: Vec<(u64, Vec<f32>, Option<String>, SpeakerConfidence, bool)> = records
            .iter()
            .filter_map(|r| {
                let emb = r.embedding.as_ref()?;
                if r.speaker_id.as_deref() == Some(LOCAL_SELF_ID) {
                    return None;
                }
                let norm: f64 = emb.iter().map(|&x| (x as f64) * (x as f64)).sum::<f64>().sqrt();
                if norm <= 1e-6 {
                    return None;
                }
                Some((
                    r.item_id,
                    l2_normalize(emb),
                    r.speaker_id.clone(),
                    r.confidence,
                    r.locked,
                ))
            })
            .collect();

        if eligible.len() < 2 {
            return HashMap::new();
        }

        let n = eligible.len();
        let mut clusters: Vec<Vec<usize>> = (0..n).map(|i| vec![i]).collect();
        let dist_threshold = (1.0 - self.config.recluster_threshold).max(0.05);

        // Precompute pairwise cosine distances
        let mut pair_dist = vec![vec![0.0f64; n]; n];
        for i in 0..n {
            for j in (i + 1)..n {
                let d = (1.0 - cosine_similarity(&eligible[i].1, &eligible[j].1)).max(0.0);
                pair_dist[i][j] = d;
                pair_dist[j][i] = d;
            }
        }

        while clusters.len() > 1 {
            let mut best_pair = (0usize, 1usize);
            let mut best_d = f64::INFINITY;
            for i in 0..clusters.len() {
                for j in (i + 1)..clusters.len() {
                    let mut sum = 0.0f64;
                    for &a in &clusters[i] {
                        for &b in &clusters[j] {
                            sum += pair_dist[a][b];
                        }
                    }
                    let avg_d = sum / ((clusters[i].len() * clusters[j].len()) as f64);
                    if avg_d < best_d {
                        best_d = avg_d;
                        best_pair = (i, j);
                    }
                }
            }
            if best_d > dist_threshold {
                break;
            }
            let (i, j) = best_pair;
            let removed = clusters.remove(j);
            clusters[i].extend(removed);
        }

        let mut inner = self.inner.lock();
        let mut updates = HashMap::new();
        let mut used_ids: HashSet<String> = eligible
            .iter()
            .filter_map(|row| if row.4 { row.2.clone() } else { None })
            .collect();

        for members in clusters {
            let mut locked_counts: HashMap<String, usize> = HashMap::new();
            let mut unlocked_counts: HashMap<String, usize> = HashMap::new();
            for &idx in &members {
                let (_, _, ref spk_id, conf, locked) = eligible[idx];
                let Some(id) = spk_id else { continue };
                if locked {
                    *locked_counts.entry(id.clone()).or_default() += 1;
                } else {
                    let weight = if matches!(conf, SpeakerConfidence::High | SpeakerConfidence::Medium) {
                        2
                    } else {
                        1
                    };
                    *unlocked_counts.entry(id.clone()).or_default() += weight;
                }
            }

            let mut canonical_id = locked_counts
                .iter()
                .max_by_key(|(_, c)| *c)
                .map(|(k, _)| k.clone());

            if canonical_id.is_none() && !unlocked_counts.is_empty() {
                let mut candidates: Vec<(String, usize)> = unlocked_counts.into_iter().collect();
                candidates.sort_by(|a, b| b.1.cmp(&a.1));
                canonical_id = candidates
                    .iter()
                    .find(|(id, _)| !used_ids.contains(id))
                    .map(|(id, _)| id.clone())
                    .or_else(|| Some(candidates[0].0.clone()));
            }

            let vec_refs: Vec<&[f32]> = members.iter().map(|&idx| eligible[idx].1.as_slice()).collect();
            let centroid = mean_normalized(&vec_refs);

            let canonical_id = canonical_id.unwrap_or_else(|| {
                Self::create_remote(&mut inner, Some(centroid.clone()), false).speaker_id
            });
            used_ids.insert(canonical_id.clone());

            let prof = if let Some(p) = inner.profiles.get_mut(&canonical_id) {
                p.centroid = Some(centroid.clone());
                p.provisional = false;
                p.clone()
            } else {
                inner.speaker_seq += 1;
                let p = SpeakerProfile {
                    speaker_id: canonical_id.clone(),
                    label: canonical_id.clone(),
                    color: Self::next_color(inner.speaker_seq - 1),
                    centroid: Some(centroid.clone()),
                    count: members.len(),
                    locked: false,
                    source: SpeakerSource::Voice,
                    provisional: false,
                };
                inner.profiles.insert(canonical_id.clone(), p.clone());
                inner.order.push(canonical_id.clone());
                p
            };

            for &idx in &members {
                let (item_id, ref emb, ref old_id, old_conf, locked) = eligible[idx];
                if locked {
                    continue;
                }
                let sim = cosine_similarity(emb, &centroid);
                let new_conf = if sim >= 0.72 {
                    SpeakerConfidence::High
                } else if sim >= 0.58 {
                    SpeakerConfidence::Medium
                } else {
                    SpeakerConfidence::Low
                };
                if old_id.as_deref() != Some(canonical_id.as_str()) || new_conf != old_conf {
                    updates.insert(item_id, (canonical_id.clone(), prof.label.clone(), new_conf));
                }
            }
        }

        updates
    }

    pub fn rename(&self, speaker_id: &str, new_label: &str) -> Option<SpeakerProfile> {
        let trimmed = new_label.trim();
        if trimmed.is_empty() {
            return None;
        }
        let mut inner = self.inner.lock();
        let prof = inner.profiles.get_mut(speaker_id)?;
        prof.label = trimmed.to_string();
        prof.locked = true;
        Some(prof.clone())
    }

    pub fn merge(&self, source_id: &str, target_id: &str) -> Option<SpeakerProfile> {
        if source_id == target_id {
            return self.get_profile(target_id);
        }
        let mut inner = self.inner.lock();
        let src = inner.profiles.remove(source_id)?;
        inner.order.retain(|id| id != source_id);
        let tgt = inner.profiles.get_mut(target_id)?;
        if let (Some(sc), Some(tc)) = (&src.centroid, &tgt.centroid) {
            let sw = src.count.max(1) as f32;
            let tw = tgt.count.max(1) as f32;
            let merged: Vec<f32> = sc
                .iter()
                .zip(tc.iter())
                .map(|(&s, &t)| (s * sw + t * tw) / (sw + tw))
                .collect();
            tgt.centroid = Some(l2_normalize(&merged));
        } else if tgt.centroid.is_none() {
            tgt.centroid = src.centroid;
        }
        tgt.count += src.count;
        tgt.locked = true;
        tgt.provisional = false;
        Some(tgt.clone())
    }

    pub fn get_profile(&self, speaker_id: &str) -> Option<SpeakerProfile> {
        self.inner.lock().profiles.get(speaker_id).cloned()
    }

    pub fn list_speakers(&self) -> Vec<SpeakerSummary> {
        let inner = self.inner.lock();
        inner
            .order
            .iter()
            .filter_map(|id| inner.profiles.get(id))
            .map(|p| SpeakerSummary {
                id: p.speaker_id.clone(),
                label: p.label.clone(),
                color: p.color.clone(),
                count: p.count,
                locked: p.locked,
                source: p.source,
            })
            .collect()
    }
}
