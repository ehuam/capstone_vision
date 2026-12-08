-- Catalog views (pipekit.catalog). Portable SQL only: DuckDB now, Postgres later; the tests also run every
-- view on SQLite. No backend functions (no regr_slope, no percentile_cont): means, counts, windows, CASE.
-- Booleans are tested as `drift` / `NOT drift`; divisions guard with NULLIF and multiply by 1.0.
-- A statement ends with ';' at the end of a line. Design: claude/catalog_design.org, section 6.

-- per chip folder: the chip_read summary as SQL (same files, same formulas)
CREATE VIEW v_chip_summary AS
WITH b AS (
    SELECT session_id, folder, COUNT(*) AS reps, AVG(fps) AS fps, MIN(fps) AS fps_min, MAX(fps) AS fps_max,
           AVG(hw_only_fps) AS hw_only_fps, AVG(hw_latency_ms) AS bench_latency_ms,
           AVG(power_avg_w) AS power_w, MIN(power_avg_w) AS power_rep_min, MAX(power_avg_w) AS power_rep_max
    FROM chip_runs WHERE tool = 'benchmark' GROUP BY session_id, folder),
r AS (
    SELECT session_id, folder, AVG(hw_latency_ms) AS run_latency_ms, AVG(overall_latency_ms) AS overall_latency_ms,
           AVG(power_avg_w) AS power_run_w, AVG(temp_avg_c) AS temp_c, MAX(temp_max_c) AS temp_max_c
    FROM chip_runs WHERE tool = 'run' GROUP BY session_id, folder)
SELECT h.session_id, h.folder, h.label, h.drift, h.hef_sha256, h.contexts, h.utc_start,
       b.reps, b.fps,
       (b.fps_max - b.fps_min) * 100.0 / NULLIF(b.fps, 0) AS fps_spread_pct,
       b.hw_only_fps,
       COALESCE(r.run_latency_ms, b.bench_latency_ms) AS hw_latency_ms,
       r.overall_latency_ms,
       b.fps * COALESCE(r.run_latency_ms, b.bench_latency_ms) / 1000.0 AS fps_x_latency,
       b.power_w,
       (b.power_rep_max - b.power_rep_min) * 100.0 / NULLIF(b.power_w, 0) AS power_spread_pct,
       r.power_run_w, h.idle_w, h.temp_start_c, r.temp_c, r.temp_max_c,
       b.power_w * 1000.0 / NULLIF(b.fps, 0) AS mj_per_frame,
       (b.power_w - h.idle_w) * 1000.0 / NULLIF(b.fps, 0) AS mj_above_idle
FROM chip_hefs h
LEFT JOIN b ON b.session_id = h.session_id AND b.folder = h.folder
LEFT JOIN r ON r.session_id = h.session_id AND r.folder = h.folder;

-- the drift HEF across a session: FPS range and power against temperature (least-squares slope, W per C)
CREATE VIEW v_drift AS
SELECT session_id, COUNT(*) AS runs, MIN(fps) AS fps_min, MAX(fps) AS fps_max,
       (MAX(fps) - MIN(fps)) * 100.0 / NULLIF(AVG(fps), 0) AS fps_spread_pct,
       (AVG(temp_c * power_w) - AVG(temp_c) * AVG(power_w))
           / NULLIF(AVG(temp_c * temp_c) - AVG(temp_c) * AVG(temp_c), 0) AS w_per_c,
       MIN(temp_c) AS temp_min_c, MAX(temp_c) AS temp_max_c
FROM v_chip_summary WHERE drift GROUP BY session_id;

-- one row per configuration (compile): identity, precision, tag rule, contexts rule (C10)
CREATE VIEW v_config AS
SELECT c.compile_key, c.optimize_key, o.split_key, c.model_name, o.opt_level, o.ratio_requested, o.ratio_achieved,
       o.synthetic, o.calibset_size, o.dw16, o.conv16, o.sixteen_bit, o.precision_overrides, o.script_extra,
       c.compiler_script, c.compiler_extra,
       COALESCE(NULLIF(c.tag, ''), NULLIF(o.tag, ''),
                (SELECT MAX(t.tag) FROM tags t WHERE t.record_key = c.optimize_key),
                (SELECT MAX(t.tag) FROM tags t WHERE t.record_key = c.compile_key), '') AS tag,
       COALESCE((SELECT MAX(h.contexts) FROM chip_hefs h WHERE h.hef_sha256 = c.hef_sha256),
                c.contexts_log, c.contexts_record) AS contexts,
       CASE WHEN EXISTS (SELECT 1 FROM chip_hefs h WHERE h.hef_sha256 = c.hef_sha256 AND h.contexts IS NOT NULL)
                THEN 'chip'
            WHEN c.contexts_log IS NOT NULL THEN 'log'
            ELSE 'record' END AS contexts_source,
       c.contexts_record, c.contexts_log, c.hef_sha256, c.hef_bytes, c.compile_s
FROM compile c
LEFT JOIN optimize o ON o.optimize_key = c.optimize_key;

-- configurations measured on a chip (drift repeats left out): the join every cost view starts from
CREATE VIEW v_config_chip AS
SELECT v.compile_key, v.optimize_key, v.split_key, v.model_name, v.opt_level, v.ratio_requested, v.ratio_achieved,
       v.synthetic, v.dw16, v.conv16, v.sixteen_bit, v.precision_overrides, v.compiler_script, v.tag,
       v.contexts, v.hef_sha256, v.hef_bytes,
       s.session_id, s.folder, s.fps, s.fps_spread_pct, s.hw_latency_ms, s.overall_latency_ms, s.fps_x_latency,
       s.power_w, s.idle_w, s.temp_max_c, s.mj_per_frame, s.mj_above_idle
FROM v_config v
JOIN v_chip_summary s ON s.hef_sha256 = v.hef_sha256 AND NOT s.drift;

-- newest ok keypoint screen per optimize record
CREATE VIEW v_kpt_latest AS
SELECT * FROM (
    SELECT k.*, ROW_NUMBER() OVER (PARTITION BY k.optimize_key
                                   ORDER BY k.created_on DESC, k.tool_version DESC, k.kpt_id DESC) AS rn
    FROM kpt k WHERE k.status = 'ok') z
WHERE rn = 1;

-- fidelity against chip cost, real (non-synthetic) records: the main figure's data (P6)
CREATE VIEW v_fidelity_cost AS
SELECT x.session_id, x.compile_key, x.optimize_key, x.model_name, x.tag, x.opt_level, x.ratio_requested,
       x.dw16, x.conv16, x.contexts, x.fps, x.hw_latency_ms, x.power_w, x.mj_per_frame, x.fps_x_latency,
       k.err_median_px, k.err_p90_px, k.err_median_pct_box, k.err_p90_pct_box, k.box_iou_median, k.misses,
       (SELECT g.median FROM kpt_groups g WHERE g.kpt_id = k.kpt_id AND g.group_name = 'ankles' AND g.unit = 'px') AS ankles_px,
       (SELECT g.median FROM kpt_groups g WHERE g.kpt_id = k.kpt_id AND g.group_name = 'feet' AND g.unit = 'px') AS feet_px,
       k.tool_version AS kpt_tool_version
FROM v_config_chip x
LEFT JOIN v_kpt_latest k ON k.optimize_key = x.optimize_key
WHERE NOT COALESCE(x.synthetic, FALSE);

-- H1: within one model, ratio, precision and compile script, how much do the levels differ on the chip
CREATE VIEW v_h1_within_model AS
SELECT session_id, model_name, ratio_requested, precision_overrides, compiler_script,
       COUNT(*) AS configs, MIN(fps) AS fps_min, MAX(fps) AS fps_max,
       (MAX(fps) - MIN(fps)) * 100.0 / NULLIF(AVG(fps), 0) AS level_spread_pct,
       MAX(fps_spread_pct) AS repeat_spread_max_pct,
       MIN(power_w) AS power_min_w, MAX(power_w) AS power_max_w,
       MIN(mj_per_frame) AS mj_min, MAX(mj_per_frame) AS mj_max
FROM v_config_chip
GROUP BY session_id, model_name, ratio_requested, precision_overrides, compiler_script;

-- the 4-bit ratio's chip cost: each configuration against r0.0 at the same model, level, precision and script
CREATE VIEW v_ratio_effect AS
SELECT a.session_id, a.model_name, a.opt_level, a.ratio_requested, a.ratio_achieved, a.compile_key,
       a.fps, a.mj_per_frame, a.hef_bytes,
       a.fps * 100.0 / NULLIF(b.fps, 0) - 100.0 AS fps_vs_r0_pct,
       a.mj_per_frame * 100.0 / NULLIF(b.mj_per_frame, 0) - 100.0 AS mj_vs_r0_pct,
       a.hef_bytes * 100.0 / NULLIF(b.hef_bytes, 0) - 100.0 AS hef_vs_r0_pct
FROM v_config_chip a
JOIN v_config_chip b ON b.session_id = a.session_id AND b.model_name = a.model_name AND b.opt_level = a.opt_level
                     AND b.ratio_requested = 0 AND b.precision_overrides = a.precision_overrides
                     AND b.compiler_script = a.compiler_script;

-- precision overrides: pairs that differ only in them (same model, split, level, ratio, compile script)
CREATE VIEW v_precision_effect AS
SELECT a.session_id, a.model_name, a.split_key, a.opt_level, a.ratio_requested,
       a.compile_key AS base_compile_key, b.compile_key AS mixed_compile_key, b.precision_overrides,
       a.contexts AS base_contexts, b.contexts AS mixed_contexts,
       a.fps AS base_fps, b.fps AS mixed_fps, b.fps * 100.0 / NULLIF(a.fps, 0) - 100.0 AS fps_change_pct,
       a.mj_per_frame AS base_mj, b.mj_per_frame AS mixed_mj,
       b.mj_per_frame * 100.0 / NULLIF(a.mj_per_frame, 0) - 100.0 AS mj_change_pct,
       ka.err_median_px AS base_err_median_px, kb.err_median_px AS mixed_err_median_px
FROM v_config_chip a
JOIN v_config_chip b ON b.session_id = a.session_id AND b.model_name = a.model_name AND b.split_key = a.split_key
                     AND b.opt_level = a.opt_level AND b.ratio_requested = a.ratio_requested
                     AND b.compiler_script = a.compiler_script
                     AND a.precision_overrides = '[]' AND b.precision_overrides <> '[]'
LEFT JOIN v_kpt_latest ka ON ka.optimize_key = a.optimize_key
LEFT JOIN v_kpt_latest kb ON kb.optimize_key = b.optimize_key;

-- H2: contexts against throughput and chip occupancy per HEF
CREATE VIEW v_h2_contexts AS
SELECT session_id, model_name, compile_key, tag, contexts, dw16, compiler_script, fps, hw_latency_ms, fps_x_latency
FROM v_config_chip;

-- ---------------------------------------------------------------- edge bench (pipekit bench records)
-- Latency: single and paced (one frame in flight). pipelined is for FPS and energy only: its latency is
-- queueing (depth x frame time). Energy per frame = W / FPS; above idle = (W - idle) / FPS.

-- the newest probe-set bench record per HEF, platform, module and params (reruns keep their rows in bench;
-- clip records, which hold video keypoints, are left out)
CREATE VIEW v_bench_latest AS
SELECT * FROM (
    SELECT b.*, ROW_NUMBER() OVER (PARTITION BY b.compile_key, b.platform, b.module_serial, b.params
                                   ORDER BY b.created_utc DESC, b.bench_key DESC) AS rn
    FROM bench b WHERE b.clip_set IS NULL) z
WHERE rn = 1;

-- one row per HEF and platform: the numbers the slides use
CREATE VIEW v_bench_summary AS
WITH p AS (
    SELECT b.bench_key, b.compile_key, b.model_name, b.tag, b.opt_level, b.ratio_requested, b.platform,
           b.module_serial, b.environment_id, b.contexts, b.hef_sha256, b.idle_w, b.idle_temp_c, b.created_utc,
           MAX(CASE WHEN w.mode = 'single' AND w.level = 'T1' THEN w.lat_p50 END) AS single_p50_ms,
           MAX(CASE WHEN w.mode = 'single' AND w.level = 'T1' THEN w.lat_p95 END) AS single_p95_ms,
           MAX(CASE WHEN w.mode = 'single' AND w.level = 'T1' THEN w.lat_p99 END) AS single_p99_ms,
           MAX(CASE WHEN w.mode = 'single' AND w.level = 'T1' THEN w.chip_p50 END) AS single_chip_p50_ms,
           MAX(CASE WHEN w.mode = 'single' AND w.level = 'T1' THEN w.tail_p50 END) AS single_tail_p50_ms,
           MAX(CASE WHEN w.mode = 'single' AND w.level = 'T1' THEN w.decode_p50 END) AS single_decode_p50_ms,
           MAX(CASE WHEN w.mode = 'single' AND w.level = 'T1' THEN w.fps END) AS single_fps_t1,
           MAX(CASE WHEN w.mode = 'single' AND w.level = 'T2' THEN w.fps END) AS single_fps_t2,
           MAX(CASE WHEN w.mode = 'single' AND w.level = 'T2' THEN w.power_avg_w END) AS single_w,
           MAX(CASE WHEN w.mode = 'pipelined' AND w.level = 'T1' THEN w.fps END) AS pipelined_fps_t1,
           MAX(CASE WHEN w.mode = 'pipelined' AND w.level = 'T2' THEN w.fps END) AS pipelined_fps,
           MAX(CASE WHEN w.mode = 'pipelined' AND w.level = 'T2' THEN w.power_avg_w END) AS pipelined_w,
           MAX(CASE WHEN w.mode = 'pipelined' AND w.level = 'T2' THEN w.mj_per_frame END) AS pipelined_mj,
           MAX(CASE WHEN w.mode = 'pipelined' AND w.level = 'T2' THEN w.temp_end_c END) AS pipelined_temp_end_c,
           MAX(CASE WHEN w.mode = 'paced' AND w.level = 'T1' THEN w.lat_p50 END) AS paced_p50_ms,
           MAX(CASE WHEN w.mode = 'paced' AND w.level = 'T1' THEN w.lat_p95 END) AS paced_p95_ms,
           MAX(CASE WHEN w.mode = 'paced' AND w.level = 'T2' THEN w.fps END) AS paced_fps,
           MAX(CASE WHEN w.mode = 'paced' AND w.level = 'T2' THEN w.power_avg_w END) AS paced_w,
           MAX(CASE WHEN w.mode = 'paced' AND w.level = 'T2' THEN w.mj_per_frame END) AS paced_mj,
           MAX(CASE WHEN w.mode = 'paced' AND w.level = 'T1' THEN w.late_releases END) AS paced_late,
           MAX(CASE WHEN w.mode = 'paced' AND w.level = 'T1' THEN w.frames END) AS paced_frames
    FROM v_bench_latest b
    JOIN bench_windows w ON w.bench_key = b.bench_key
    GROUP BY b.bench_key, b.compile_key, b.model_name, b.tag, b.opt_level, b.ratio_requested, b.platform,
             b.module_serial, b.environment_id, b.contexts, b.hef_sha256, b.idle_w, b.idle_temp_c, b.created_utc)
SELECT p.*,
       (p.pipelined_w - p.idle_w) * 1000.0 / NULLIF(p.pipelined_fps, 0) AS pipelined_mj_above_idle,
       (p.paced_w - p.idle_w) * 1000.0 / NULLIF(p.paced_fps, 0) AS paced_mj_above_idle,
       (p.single_tail_p50_ms + p.single_decode_p50_ms) * 100.0 / NULLIF(p.single_p50_ms, 0) AS host_share_pct,
       p.pipelined_fps * 100.0 / NULLIF(p.single_fps_t1, 0) - 100.0 AS pipelining_gain_pct,
       p.single_fps_t2 * 100.0 / NULLIF(p.single_fps_t1, 0) - 100.0 AS single_t2_vs_t1_pct,
       p.pipelined_fps * 100.0 / NULLIF(p.pipelined_fps_t1, 0) - 100.0 AS pipelined_t2_vs_t1_pct,
       CASE WHEN p.paced_late * 10 > p.paced_frames THEN 1 ELSE 0 END AS paced_saturated
FROM p;

-- the bench (whole path, Python) against the chip sweep (hailortcli) for the same HEF
CREATE VIEW v_bench_vs_chip AS
SELECT s.bench_key, s.compile_key, s.model_name, s.tag, s.opt_level, s.ratio_requested, s.platform, s.contexts,
       c.session_id, c.fps AS chip_fps, s.pipelined_fps,
       s.pipelined_fps * 100.0 / NULLIF(c.fps, 0) - 100.0 AS fps_vs_chip_pct,
       c.hw_latency_ms AS chip_latency_ms, s.single_chip_p50_ms, s.single_p50_ms,
       c.mj_per_frame AS chip_mj, s.pipelined_mj,
       s.pipelined_mj * 100.0 / NULLIF(c.mj_per_frame, 0) - 100.0 AS mj_vs_chip_pct,
       c.idle_w AS chip_idle_w, s.idle_w AS bench_idle_w, s.host_share_pct
FROM v_bench_summary s
JOIN v_chip_summary c ON c.hef_sha256 = s.hef_sha256 AND NOT c.drift;

-- the device's own counters against the Proxmox host's, per window (VM only); rates over each side's span.
-- guest jiffies are USER_HZ 100; timestamps compared on their first 23 characters (millisecond UTC)
CREATE VIEW v_bench_agreement AS
WITH o AS (
    SELECT w.bench_key, w.mode, w.level, COUNT(*) AS samples,
           MAX(s.epoch_ns) - MIN(s.epoch_ns) AS span_ns,
           MAX(s.vcpu_run_ns) - MIN(s.vcpu_run_ns) AS host_run_ns,
           MAX(s.vcpu_wait_ns) - MIN(s.vcpu_wait_ns) AS host_wait_ns,
           MAX(s.vfio_irq) - MIN(s.vfio_irq) AS host_irq
    FROM bench_windows w
    JOIN observer_samples s ON SUBSTR(s.utc, 1, 23) >= SUBSTR(w.utc_start, 1, 23)
                           AND SUBSTR(s.utc, 1, 23) <= SUBSTR(w.utc_end, 1, 23)
    GROUP BY w.bench_key, w.mode, w.level)
SELECT w.bench_key, b.model_name, b.platform, w.mode, w.level, w.seconds, o.samples, o.span_ns / 1.0e9 AS span_s,
       w.busy_j / 100.0 / NULLIF(w.seconds, 0) AS guest_busy_cpus,
       o.host_run_ns * 1.0 / NULLIF(o.span_ns, 0) AS host_vcpu_busy_cpus,
       (w.busy_j / 100.0 / NULLIF(w.seconds, 0)) / NULLIF(o.host_run_ns * 1.0 / NULLIF(o.span_ns, 0), 0) AS busy_ratio,
       w.steal_j / 100.0 / NULLIF(w.seconds, 0) AS guest_steal_cpus,
       o.host_wait_ns * 1.0 / NULLIF(o.span_ns, 0) AS host_wait_cpus,
       w.hailo_irq * 1.0 / NULLIF(w.seconds, 0) AS guest_irq_per_s,
       o.host_irq * 1.0e9 / NULLIF(o.span_ns, 0) AS host_irq_per_s
FROM bench_windows w
JOIN bench b ON b.bench_key = w.bench_key
JOIN o ON o.bench_key = w.bench_key AND o.mode = w.mode AND o.level = w.level
WHERE o.samples >= 2;

-- the main figure's data with the edge numbers beside the chip's (one row per configuration and platform)
CREATE VIEW v_fidelity_cost_bench AS
SELECT f.*, s.platform, s.single_p50_ms, s.single_p95_ms, s.paced_p50_ms, s.paced_p95_ms, s.paced_saturated,
       s.pipelined_fps, s.pipelined_mj, s.pipelined_mj_above_idle, s.paced_mj, s.paced_mj_above_idle,
       s.host_share_pct
FROM v_fidelity_cost f
JOIN v_bench_summary s ON s.compile_key = f.compile_key;

-- everything to fix before trusting a figure
CREATE VIEW v_problems AS
SELECT severity, kind, table_name, subject, message, check_id
FROM checks;
