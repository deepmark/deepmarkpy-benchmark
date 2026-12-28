"""The basic benchmark report: accuracy per attack, plus charts.

One section per attack family, with columns from the config's
``MetricResolver``: an accuracy table (BER and EMR join it when each takes
one column), a table per metric configured with several statistics, one
compact table for the remaining metrics, then the timing tables.
"""

import json
import os
import logging
from typing import Dict, Mapping, Optional, Union

from deepmarkpy.utils import report_charts
from deepmarkpy.utils.attack_groups import (
    GROUP_ORDER,
    OTHER_GROUP_KEY,
    group_attacks,
    group_label,
)
from deepmarkpy.utils.latex_helpers import (
    DETECTION_COUNTS,
    MetricCaveats,
    compact_header,
    container_section,
    crop_note,
    detection_note,
    display_attack_name,
    duration_label_tex,
    detection_rate,
    efficiency_tables,
    embedding_cost_line,
    figure_block,
    files_measured,
    format_detection_cell,
    format_emr_cell,
    format_metric_cell,
    grid_table,
    has_detection_counts,
    make_preamble,
    part_heading,
    slugify,
    metric_label,
    stat_header,
)
from deepmarkpy.utils.metric_resolver import (
    ALL_STATISTICS,
    EFFICIENCY_METRICS,
    PER_FILE_EFFICIENCY_METRICS,
    MetricResolver,
)

logger = logging.getLogger(__name__)

StatsValue = Union[float, Mapping[str, float]]

# The no-attack row is the baseline the attacks are read against, not an
# attack: the summary states it on its own line and leaves it out of the
# mean, the findings, the ranking and the tiers.
BASELINE_ATTACK = "NoAttack"


def _is_baseline(name):
    return name.split(" (", 1)[0] == BASELINE_ATTACK


class BenchmarkReportGenerator:
    """Generate LaTeX reports for benchmark results with visualizations."""

    def __init__(self, report_dir: str = "report", resolver: MetricResolver = None,
                 is_zero_bit: bool = False):
        """
        Args:
            report_dir: where the ``.tex``, ``.pdf`` and charts are written.
            resolver: decides every table's metrics and statistic columns;
                defaults to the built-in ``ATTACK_GROUPS`` matrix.
            is_zero_bit: the model reports detection rather than bit
                agreement, which moves the charts' chance line from 50 to 0.
        """
        self.report_dir = report_dir
        self.resolver = resolver or MetricResolver.from_attack_groups()
        self.is_zero_bit = bool(is_zero_bit)
        self.ensure_report_dir()
        self._has_deepmark_cls = os.path.exists(os.path.join(self.report_dir, "deepmark.cls"))

    def ensure_report_dir(self):
        """Ensure the report directory exists."""
        if not os.path.exists(self.report_dir):
            os.makedirs(self.report_dir)

    def _preamble(self, title, author):
        """Generate LaTeX preamble with deepmark class fallback."""
        return make_preamble(title, author, self._has_deepmark_cls,
                             extra_packages=("xcolor",))

    # ------------------------------------------------------------------
    # Stats access
    # ------------------------------------------------------------------

    @property
    def _accuracy_statistic(self) -> str:
        """The accuracy statistic read outside any group."""
        return self._accuracy_statistic_for(None)

    def _accuracy_statistic_for(self, attack_name=None) -> str:
        """The accuracy statistic to read for one attack.

        The first its group configures that is a level rather than the
        ``std`` spread, else ``mean``.
        """
        group_key = (self.resolver.group_for_attack(attack_name)
                     if attack_name else None)
        configured = self.resolver.statistics_for(group_key, "accuracy")
        return next((s for s in configured if s != "std"), "mean")

    def _accuracy_label_for(self, stats) -> str:
        """Axis label for a chart over ``stats``: their shared statistic, if any."""
        if self._headline_is_tp(stats):
            return "TP rate"
        statistics = {
            self._accuracy_statistic_for(name)
            for name in (stats or {})
        }
        if len(statistics) == 1:
            return stat_header(statistics.pop())
        if not statistics:
            return stat_header(self._accuracy_statistic)
        return "per-group statistic"

    def _headline_is_tp(self, stats) -> bool:
        """Whether ``stats`` are a zero-bit model's, headlined by the TP rate."""
        return self.is_zero_bit and has_detection_counts((stats or {}).values())

    def _accuracy_of(self, value: StatsValue, attack_name=None) -> Optional[float]:
        """Headline accuracy for an attack, in its group's statistic.

        A bare float is the accuracy itself. A stats dict without that
        statistic falls back to the mean, then to any accuracy statistic,
        and only then to 0. A zero-bit model with detection counts has no
        accuracy and is headlined by its TP rate, what its accuracy used to
        measure. A model scored on the files it detected has no accuracy
        when it detected none: that is None, not 0.
        """
        if not isinstance(value, Mapping):
            return float(value or 0.0)
        if self.is_zero_bit and value.get("tp_n") is not None:
            return detection_rate(value, "tp")

        key = f"accuracy_{self._accuracy_statistic_for(attack_name)}"
        for candidate in (key, "accuracy_mean"):
            found = value.get(candidate)
            if found is not None:
                return float(found)
        # By statistic name: accuracy_n is a count, and accuracy_cross_model_*
        # is CrossModelAttack's second model's score.
        for statistic in ALL_STATISTICS:
            found = value.get(f"accuracy_{statistic}")
            if found is not None and statistic != "std":
                return float(found)
        if value.get("tp_n") is not None:
            return None
        return 0.0

    def _headline_values(self, stats):
        """``{attack: headline value}`` for the attacks that have one, baseline aside."""
        values = {name: self._accuracy_of(value, name) for name, value in stats.items()
                  if not _is_baseline(name)}
        return {name: value for name, value in values.items() if value is not None}

    def _undetected(self, stats):
        """Display names of the attacks with no headline value: no file was detected.

        A model scored on the files it detected has no accuracy for these, so
        they are absent from the mean, the ranking and the tiers, and must be
        named wherever those are.
        """
        return [display_attack_name(name) for name, value in stats.items()
                if not _is_baseline(name) and self._accuracy_of(value, name) is None]

    def _baseline_line(self, stats):
        """The no-attack row's accuracy, TP and FP, as one summary line, or ''."""
        name = next((name for name in stats if _is_baseline(name)), None)
        if name is None:
            return ""
        value = stats[name]
        parts = []
        if not self._headline_is_tp(stats):
            accuracy = self._accuracy_of(value, name)
            statistic = self._accuracy_label_for(stats).lower()
            parts.append(f"accuracy ({statistic}) " + (
                "-- (no file detected)" if accuracy is None else f"{accuracy:.2f}\\%"))
        if has_detection_counts([value]):
            parts += [f"{header} {format_detection_cell(value, prefix)}"
                      for prefix, header in DETECTION_COUNTS]
        if not parts:
            return ""
        return ("\\noindent\\textbf{No-attack baseline:} " + ", ".join(parts)
                + "\n\\\\{\\footnotesize What the attacks are read against; not "
                "in the mean or the findings.}\n\n")

    def _undetected_sentence(self, stats):
        """`` Not drawn, as no file was detected: A, B.`` for a caption, or ''."""
        undetected = self._undetected(stats)
        if not undetected:
            return ""
        return f" Not drawn, as no file was detected: {', '.join(undetected)}."

    @staticmethod
    def _stat_of(value: StatsValue, key: str, default=None):
        """Return an arbitrary key from a per-attack stats dict, or ``default``."""
        if isinstance(value, Mapping):
            return value.get(key, default)
        return default

    # ------------------------------------------------------------------
    # Chart
    # ------------------------------------------------------------------

    @property
    def _chance_floor(self) -> float:
        """Accuracy a failed detection lands on, for the charts' reference line."""
        return 0.0 if self.is_zero_bit else 50.0

    def create_gradient_bar_chart(self, stats: Dict[str, StatsValue],
                                  output_path: str) -> bool:
        """Draw the attacks ranked worst-first by their accuracy statistic."""
        values = {
            display_attack_name(name): value
            for name, value in self._headline_values(stats).items()
        }
        return report_charts.accuracy_ranking(
            values, output_path,
            statistic_label=self._accuracy_label_for(stats),
            chance_floor=self._chance_floor,
        )

    def _strength_figure(self, stats, name_key):
        """Accuracy across the versions of this section's ladder attacks."""
        series = report_charts.version_series(
            list(stats), lambda name: self._accuracy_of(stats[name], name),
        )
        if not series:
            return ""

        filename = f"attack_strength_{name_key}.png"
        drawn = report_charts.attack_strength_curves(
            series, os.path.join(self.report_dir, filename),
            statistic_label=self._accuracy_label_for(stats),
            chance_floor=self._chance_floor,
        )
        if not drawn:
            return ""
        return "\n\n" + figure_block(
            filename,
            "Detection accuracy across the configured versions of the same "
            "attack, in the order the configuration declares them, which need "
            "not be strength order.",
            f"fig:attack_strength_{name_key}",
        )

    # ------------------------------------------------------------------
    # Tables
    # ------------------------------------------------------------------

    def generate_latex_table(self, stats: Dict[str, StatsValue],
                             group_key: str = None,
                             label_suffix: str = "") -> str:
        """Build every table for one attack group.

        Args:
            stats: ``{attack_name: per-attack stats dict}`` for the attacks
                in this group.
            group_key: which group's configuration to apply. ``None`` uses
                ``metrics.defaults`` alone.
            label_suffix: appended to every ``\\label`` so the same group
                can appear once per duration bin without clashing.
        """
        sorted_attacks = sorted(stats.items())
        if not sorted_attacks:
            return ""

        caption_word = (
            "the attack type" if len(sorted_attacks) == 1
            else "different attack types"
        )
        suffix = f"_{label_suffix}" if label_suffix else ""
        name_key = f"{group_key or 'all'}{suffix}"

        def per_metric_table(metric, statistics):
            return self._metric_table(
                sorted_attacks, [(metric, s) for s in statistics],
                [stat_header(s) for s in statistics],
                f"{metric_label(metric)} statistics for {caption_word}.",
                f"tab:benchmark_{metric}_{name_key}",
            )

        # The strength curves read the accuracy column, so they follow its table.
        tables = [
            self._accuracy_table(
                sorted_attacks, group_key, caption_word,
                f"tab:benchmark_accuracy_{name_key}",
            ) + self._strength_figure(stats, name_key)
        ]
        if not self.is_zero_bit:
            tables.append(self._detection_table(
                sorted_attacks, caption_word, f"tab:benchmark_detection_{name_key}",
            ))

        enabled = self.resolver.metrics_for_group(group_key)
        compact = []
        silent = []
        for metric in enabled:
            # Accuracy, BER and EMR are in the accuracy table; timings below.
            if metric in ("accuracy", "ber", "emr") or metric in EFFICIENCY_METRICS:
                continue
            if not self._has_data(sorted_attacks, metric):
                silent.append(metric)
                continue
            statistics = self.resolver.statistics_for(group_key, metric)
            if len(statistics) > 1:
                tables.append(per_metric_table(metric, statistics))
            elif statistics:
                compact.append((metric, statistics[0]))

        # BER with one statistic is a column of the accuracy table.
        if "ber" in enabled and not self.is_zero_bit:
            ber_statistics = self.resolver.statistics_for(group_key, "ber")
            if len(ber_statistics) > 1:
                tables.append(per_metric_table("ber", ber_statistics))

        if compact:
            tables.append(self._metric_table(
                sorted_attacks, compact,
                [compact_header(m, s) for m, s in compact],
                f"Audio quality and intelligibility for {caption_word}.",
                f"tab:benchmark_metrics_{name_key}",
            ))

        tables.append(self._efficiency_table(
            sorted_attacks, group_key, caption_word,
            f"tab:benchmark_efficiency_{name_key}",
        ))

        body = "\n\n".join(t for t in tables if t)
        return body + self._footnotes(sorted_attacks, silent)

    def _efficiency_table(self, sorted_attacks, group_key, caption_word, label):
        """Timing tables, one row per attack; embedding time is in the summary."""
        metrics = [
            m for m in self.resolver.metrics_for_group(group_key,
                                                       bucket="efficiency")
            if m not in PER_FILE_EFFICIENCY_METRICS
            and self._has_data(sorted_attacks, m)
        ]
        return efficiency_tables(
            "Attack Type",
            [(display_attack_name(name), value) for name, value in sorted_attacks],
            metrics,
            lambda metric: self.resolver.statistics_for(group_key, metric),
            f"for {caption_word}", label,
            value_of=lambda value, metric, statistic: self._stat_of(
                value, f"{metric}_{statistic}"),
        )

    @staticmethod
    def _has_data(sorted_attacks, metric):
        """Whether any attack has a value under any ``<metric>_<statistic>`` key."""
        prefix = f"{metric}_"
        return any(
            key.startswith(prefix) and key != f"{metric}_n" and value is not None
            for _, entry in sorted_attacks
            if isinstance(entry, Mapping)
            for key, value in entry.items()
        )

    @staticmethod
    def _detection_table(sorted_attacks, caption_word, label):
        """TP and FP per attack, for a model declaring returns_is_watermarked; else ''."""
        if not has_detection_counts(value for _, value in sorted_attacks):
            return ""
        rows = [
            (display_attack_name(name),
             [format_detection_cell(value, prefix) for prefix, _ in DETECTION_COUNTS])
            for name, value in sorted_attacks
        ]
        return grid_table(
            "Attack Type", [header for _, header in DETECTION_COUNTS], rows,
            f"True and false positives for {caption_word}.", label,
        )

    def _accuracy_table(self, sorted_attacks, group_key, caption_word, label):
        """Accuracy statistics, plus single-valued BER and EMR, plus TP and FP.

        A zero-bit model with detection counts has no accuracy, BER or EMR:
        its table is TP and FP alone.
        """
        detection = has_detection_counts(v for _, v in sorted_attacks)
        tp_only = self.is_zero_bit and detection
        statistics = [] if tp_only else self.resolver.statistics_for(group_key, "accuracy")
        headers = [stat_header(s) for s in statistics]

        ber_statistics = self.resolver.statistics_for(group_key, "ber")
        inline_ber = (
            not self.is_zero_bit
            and self.resolver.is_enabled(group_key, "ber")
            and len(ber_statistics) == 1
        )
        if inline_ber:
            headers.append(metric_label("ber"))

        show_emr = self.resolver.is_enabled(group_key, "emr") and not tp_only
        if show_emr:
            headers.append(metric_label("emr"))

        # A multi-bit model's TP and FP get a table of their own (below), so
        # this one keeps its width; a zero-bit model's are all it reports.
        if tp_only:
            headers += [header for _, header in DETECTION_COUNTS]

        rows = []
        for attack_name, value in sorted_attacks:
            cells = []
            n_files = self._stat_of(value, "accuracy_n")
            failures = self._stat_of(value, "detection_failures", 0) or 0

            for statistic in statistics:
                raw = self._stat_of(value, f"accuracy_{statistic}")
                if raw is None and not isinstance(value, Mapping):
                    raw = float(value) if statistic == "mean" else None
                cell = format_metric_cell("accuracy", raw, "--")
                # Only the headline column carries the scored-file count.
                if (statistic == statistics[0] and failures and raw is not None
                        and n_files is not None):
                    cell += f"\\textsuperscript{{({int(n_files) - int(failures)})}}"
                cells.append(cell)

            if inline_ber:
                cells.append(format_metric_cell(
                    "ber", self._stat_of(value, f"ber_{ber_statistics[0]}"), "--",
                ))

            if show_emr:
                # Over every file: accuracy_n counts only the detected ones
                # when the model decides presence.
                cells.append(format_emr_cell(
                    self._stat_of(value, "emr_count"),
                    files_measured(value),
                    self._stat_of(value, "emr_rate"),
                ))

            if tp_only:
                cells += [format_detection_cell(value, prefix)
                          for prefix, _ in DETECTION_COUNTS]

            rows.append((display_attack_name(attack_name), cells))

        caption = ("Watermark detection (true and false positives)" if tp_only
                   else "Watermark detection accuracy")
        return grid_table(
            "Attack Type", headers, rows,
            f"{caption} for {caption_word}.", label,
        )

    def _metric_table(self, sorted_attacks, columns, headers, caption, label):
        """One row per attack, one column per ``(metric, statistic)``.

        A metric's first statistic carries the caveat mark and, when the
        metric scored fewer files than the accuracy, its ``$n$``.
        """
        rows = []
        caveats = MetricCaveats()
        for attack_name, value in sorted_attacks:
            n_files = files_measured(value)
            first = {}
            cells = []
            for metric, statistic in columns:
                first.setdefault(metric, statistic)
                raw = self._stat_of(value, f"{metric}_{statistic}")
                if raw is None:
                    cells.append("N/A")
                    continue
                cell = format_metric_cell(metric, raw)
                if statistic == first[metric]:
                    cell += caveats.mark(attack_name, metric)
                    metric_n = self._stat_of(value, f"{metric}_n")
                    if (metric_n is not None and n_files is not None
                            and metric_n < n_files):
                        cell += f" ($n$={int(metric_n)})"
                cells.append(cell)
            rows.append((display_attack_name(attack_name), cells))

        return grid_table(
            "Attack Type", headers, rows, caption, label,
        ) + caveats.footnote()

    def _footnotes(self, sorted_attacks, silent_metrics=()):
        """Coverage notes for the tables just built."""
        any_failures = any(
            self._stat_of(value, "detection_failures", 0)
            for _, value in sorted_attacks
        )
        notes = ""
        if has_detection_counts(value for _, value in sorted_attacks):
            note = detection_note((value for _, value in sorted_attacks), self.is_zero_bit)
            notes += f"\n\n{{\\noindent\\footnotesize {note}}}\n"
        if any_failures:
            notes += (
                "\n\n{\\noindent\\footnotesize A superscript count marks values "
                "that include files where the detector returned no usable "
                "watermark; those files are scored at the random-guess floor "
                "(50\\%), not measured.}\n"
            )
        if silent_metrics:
            names = ", ".join(metric_label(m) for m in silent_metrics)
            notes += (
                "\n\n{\\noindent\\footnotesize Enabled in the configuration but "
                f"not reported here, because no value was produced for any "
                f"attack in this section: {names}. This usually means the "
                "metric's service or optional package was unavailable; see "
                "\\texttt{run\\_metadata.json}.}\n"
            )
        return notes

    # ------------------------------------------------------------------
    # Document assembly
    # ------------------------------------------------------------------

    def _grouped_sections(self, stats, label_suffix=""):
        """One section per attack family present in ``stats``."""
        grouped = group_attacks(list(stats))
        ordered = [k for k in GROUP_ORDER if k in grouped]
        if OTHER_GROUP_KEY in grouped:
            ordered.append(OTHER_GROUP_KEY)

        sections = []
        for key in ordered:
            subset = {
                name: stats[name] for name in grouped[key]["attacks"]
                if name in stats
            }
            table = self.generate_latex_table(subset, key, label_suffix)
            if not table:
                continue
            sections.append(
                "\\needspace{5\\baselineskip}\n"
                f"\\section{{{group_label(key, grouped[key]['label'])}}}\n\n"
                f"\\noindent Results computed over "
                f"{self._n_files_phrase(subset)}.\n\n{table}"
            )
        return sections

    @staticmethod
    def _n_files_phrase(stats):
        counts = {
            files_measured(value) for value in stats.values()
            if files_measured(value) is not None
        }
        if len(counts) == 1:
            n = counts.pop()
            return f"{int(n)} audio {'file' if n == 1 else 'files'}"
        return f"{len(stats)} attack(s)"

    def calculate_mean_accuracy(self, stats: Dict[str, StatsValue]) -> float:
        """Mean of the per-attack values, weighting every attack equally.

        This averages over the attacks actually run, not over any defined
        attack distribution, so it moves when the attack selection changes.
        Report it alongside that count (see ``generate_latex_report``).
        """
        accuracies = list(self._headline_values(stats).values())
        if not accuracies:
            return 0.0
        return sum(accuracies) / len(accuracies)

    def generate_latex_report(self, stats: Dict[str, StatsValue],
                              model_name: str = "DeepMark",
                              chart_filename: str = "benchmark_chart.png",
                              crop_before_attack: float = None,
                              containers=None) -> str:
        """
        Generate complete LaTeX report content.

        Args:
            stats: Dictionary with attack names as keys and per-attack stats
            model_name: Name of the watermarking model
            chart_filename: Filename of the generated chart, or None to leave
                the figure out
            crop_before_attack: If set, percentage cropped before attacks

        Returns:
            Complete LaTeX document as string
        """
        mean_accuracy = self.calculate_mean_accuracy(stats)
        attack_count = sum(1 for name in stats if not _is_baseline(name))

        preamble = self._preamble(
            f"Benchmark Report: {model_name}",
            "DeepMark Benchmark System",
        )

        attack_word = "attack type" if attack_count == 1 else "different attack types"
        coverage_phrase = (
            "a single attack type" if attack_count == 1
            else f"{attack_count} {attack_word}"
        )

        crop = crop_note(crop_before_attack)
        if crop:
            crop = " " + crop

        statistic = self._accuracy_label_for(stats)
        chart_block = ""
        if chart_filename:
            chart_block = figure_block(
                chart_filename,
                f"Attacks ranked by watermark detection accuracy ({statistic}), "
                f"worst first. Bar colour is the robustness tier; the dashed "
                f"line is the accuracy a failed detection already scores, so a "
                f"bar reaching it carries no information."
                + self._undetected_sentence(stats),
                "fig:benchmark_chart",
            )

        # The mean covers the attacks with a value; one with no file detected
        # has no accuracy, so it is named rather than silently left out.
        undetected = self._undetected(stats)
        scored_count = len(self._headline_values(stats))
        scope = "attacks with a detected file" if undetected else "attacks run"
        left_out = (f" Not in it, as no file was detected: {', '.join(undetected)}."
                    if undetected else "")
        headline = (statistic if self._headline_is_tp(stats)
                    else f"Accuracy ({statistic})")
        summary = (
            "\\section{Summary}\n\n"
            f"\\noindent\\textbf{{{headline} across the "
            f"{scored_count} {scope}:}} {mean_accuracy:.2f}\\%\n"
            "\\\\{\\footnotesize Unweighted mean of the per-attack values; it "
            f"depends on which attacks were selected.{left_out}}}\n\n"
            + self._baseline_line(stats)
            + self._key_findings(stats)
            + self._embedding_cost_line(stats)
            + chart_block
            + "\n" + self._performance_breakdown(stats)
        )

        sections = "\n\n".join(self._grouped_sections(stats))
        sections += "\n\n" + container_section(containers or [])

        return (
            f"{preamble}\n\n"
            "% -------------------- Abstract --------------------\n"
            "\\begin{abstract}\n"
            f"This report presents the benchmark results for the {model_name} "
            f"watermarking model across various attack scenarios. The evaluation "
            f"covers {coverage_phrase}, measuring the robustness of watermark "
            f"detection under adversarial conditions using the DeepMark benchmark "
            f"framework.{crop}\n"
            "\\end{abstract}\n\n"
            f"{summary}\n\n"
            f"{sections}\n\n"
            "\\end{document}"
        )

    def _embedding_cost_line(self, stats):
        """The per-file embedding time and real-time factor, stated once for the run, or ''."""
        # A run-level cost, copied onto every attack entry alike.
        row = next(iter(stats.values()), None)
        if not isinstance(row, Mapping):
            return ""

        def values(metric):
            if not self.resolver.is_enabled(None, metric):
                return {}, []
            statistics = self.resolver.statistics_for(None, metric)
            return {s: row.get(f"{metric}_{s}") for s in statistics}, statistics

        return embedding_cost_line(*values("embed_latency"), *values("embed_rtf"))

    def _key_findings(self, stats):
        """Name the most and least damaging attacks, those at chance, and the spread."""
        accuracy_by_attack = {
            display_attack_name(name): value
            for name, value in self._headline_values(stats).items()
        }
        undetected = self._undetected(stats)
        if len(accuracy_by_attack) + len(undetected) < 2:
            return ""

        ordered = sorted(accuracy_by_attack.items(), key=lambda kv: kv[1])
        floor = self._chance_floor
        statistic = self._accuracy_label_for(stats).lower()

        # An attack after which no file was detected is the most damaging, and
        # has no accuracy to rank by, so it leads the list.
        worst = ([f"{name} (no file detected)" for name in undetected]
                 + [f"{name} ({score:.1f}\\%)"
                    for name, score in ordered[:max(0, 3 - len(undetected))]])
        at_floor = [name for name, score in ordered if score <= floor + 1.0]

        items = [
            "  \\item \\textbf{Most damaging:} " + ", ".join(worst)
            + (" --- TP rate." if self._headline_is_tp(stats)
               else f" --- {statistic} accuracy."),
        ]
        if ordered:
            best = ordered[-1]
            items.append(f"  \\item \\textbf{{Least damaging:}} {best[0]} "
                         f"({best[1]:.1f}\\%).")
            if at_floor:
                word = "attack leaves" if len(at_floor) == 1 else "attacks leave"
                items.append(
                    f"  \\item \\textbf{{At or below the chance floor "
                    f"({floor:.0f}\\%):}} {len(at_floor)} {word} the detector no "
                    f"better than guessing --- {', '.join(at_floor)}."
                )
            else:
                items.append(
                    f"  \\item \\textbf{{Chance floor ({floor:.0f}\\%):}} no "
                    f"attack drove detection down to it."
                )

        if len(ordered) >= 2:
            spread = ordered[-1][1] - ordered[0][1]
            items.append(
                f"  \\item \\textbf{{Spread:}} {spread:.1f} percentage points "
                f"between the best and worst attack, so the headline mean above "
                f"stands for a wide range rather than a typical case."
            )

        return (
            "\\noindent\\textbf{Key findings}\n\n\\begin{itemize}\n"
            + "\n".join(items) + "\n\\end{itemize}\n\n"
        )

    def _performance_breakdown(self, stats):
        """The four robustness tiers, as an itemised list."""
        accuracy_by_attack = self._headline_values(stats)
        tiers = [
            ("Excellent Performance ($\\geq$95\\%)",
             [a for a in accuracy_by_attack.values() if a >= 95]),
            ("Good Performance (85-95\\%)",
             [a for a in accuracy_by_attack.values() if 85 <= a < 95]),
            ("Fair Performance (70-85\\%)",
             [a for a in accuracy_by_attack.values() if 70 <= a < 85]),
            ("Poor Performance ($<$70\\%)",
             [a for a in accuracy_by_attack.values() if a < 70]),
            ("No file detected", self._undetected(stats)),
        ]

        items = ""
        for label, members in tiers:
            if not members:
                continue
            word = "attack" if len(members) == 1 else "attacks"
            items += f"  \\item \\textbf{{{label}:}} {len(members)} {word}\n"

        if not items:
            return ""
        return (
            "\\noindent The watermarking model demonstrates the following "
            "levels of robustness:\n\n\\begin{itemize}\n" + items + "\\end{itemize}\n"
        )

    def _is_grouped_stats(self, stats):
        """Detect if stats dict is duration-grouped format."""
        if not stats:
            return False
        first_val = next(iter(stats.values()))
        return isinstance(first_val, dict) and "stats" in first_val and "n_files" in first_val

    def generate_full_report(self, stats_file: str = "benchmark_stats.json",
                           model_name: str = "DeepMark",
                           crop_before_attack: float = None,
                           containers=None):
        """
        Generate complete benchmark report with chart and LaTeX document.

        Supports both flat stats (single group) and duration-grouped stats
        (per-group sections in the report).
        """
        try:
            with open(stats_file, 'r') as f:
                stats = json.load(f)

            if self._is_grouped_stats(stats):
                return self._generate_grouped_report(
                    stats, model_name, crop_before_attack, containers,
                )

            logger.info(f"Loaded benchmark statistics for {len(stats)} attacks")

            chart_path = os.path.join(self.report_dir, "benchmark_chart.png")
            drawn = self.create_gradient_bar_chart(stats, chart_path)

            latex_content = self.generate_latex_report(
                stats, model_name, "benchmark_chart.png" if drawn else None,
                crop_before_attack=crop_before_attack, containers=containers,
            )

            latex_path = os.path.join(self.report_dir, "benchmark_report.tex")
            with open(latex_path, 'w') as f:
                f.write(latex_content)

            logger.info(f"LaTeX report saved to {latex_path}")
            self._compile(latex_path)
            return latex_path, chart_path

        except FileNotFoundError:
            logger.error(f"Benchmark statistics file not found: {stats_file}")
            raise
        except Exception as e:
            logger.error(f"Error generating report: {e}")
            raise

    def _compile(self, latex_path):
        from deepmarkpy.utils.latex_helpers import compile_latex

        compile_latex(self.report_dir,
                      os.path.splitext(os.path.basename(latex_path))[0])

    def _generate_grouped_report(self, grouped_stats, model_name,
                                 crop_before_attack, containers=None):
        """Generate report with per-duration-group sections."""
        preamble = self._preamble(
            f"{model_name} Benchmark Results (by Duration)",
            "DeepMark Benchmark",
        )

        parts = []
        first_group_stats = None

        for group_label_text, group_data in grouped_stats.items():
            group_stats = group_data["stats"]
            n_files = group_data["n_files"]

            if first_group_stats is None:
                first_group_stats = group_stats

            safe_label = duration_label_tex(group_label_text)
            # \label names must be plain ASCII under pdflatex; ≥ is not.
            suffix = slugify(group_label_text)
            sections = self._grouped_sections(group_stats, label_suffix=suffix)

            # Each bin gets its own ranking chart.
            filename = f"benchmark_chart_{slugify(group_label_text)}.png"
            figure = ""
            if self.create_gradient_bar_chart(
                group_stats, os.path.join(self.report_dir, filename),
            ):
                figure = figure_block(
                    filename,
                    f"Attacks ranked by detection accuracy "
                    f"({self._accuracy_label_for(group_stats)}) for "
                    f"{safe_label}, worst first."
                    + self._undetected_sentence(group_stats),
                    f"fig:benchmark_chart_{slugify(group_label_text)}",
                ) + "\n"

            parts.append(
                part_heading(safe_label, f"{n_files} files")
                + self._embedding_cost_line(group_stats)
                + figure
                + self._key_findings(group_stats)
                + "\n\n".join(sections)
            )

        # The crop applies to every bin, so it is stated once above them.
        crop = crop_note(crop_before_attack)
        if crop:
            crop = f"\\noindent {crop}\n\n"

        latex_content = (
            f"{preamble}\n\n" + crop + "\n\n".join(parts)
            + "\n\n" + container_section(containers or [])
            + "\n\n\\end{document}"
        )

        latex_path = os.path.join(self.report_dir, "benchmark_report.tex")
        with open(latex_path, 'w') as f:
            f.write(latex_content)
        logger.info(f"LaTeX report saved to {latex_path}")

        # The unsuffixed chart shows the "Overall" bin, else the first one.
        chart_path = os.path.join(self.report_dir, "benchmark_chart.png")
        overall = grouped_stats.get("Overall", {}).get("stats") or first_group_stats
        if overall:
            self.create_gradient_bar_chart(overall, chart_path)

        self._compile(latex_path)
        return latex_path, chart_path


def generate_benchmark_report(stats_file: str = "benchmark_stats.json",
                            model_name: str = "DeepMark",
                            report_dir: str = "report",
                            resolver: MetricResolver = None,
                            crop_before_attack: float = None,
                            is_zero_bit: bool = False,
                            containers=None):
    """
    Convenience function to generate a complete benchmark report.

    Args:
        stats_file: Path to the benchmark statistics JSON file
        model_name: Name of the watermarking model
        report_dir: Directory to save the report files
        resolver: metric/statistic configuration for every table
        crop_before_attack: If set, percentage cropped before attacks
        is_zero_bit: model reports detection rather than bit agreement,
            which moves the chance-floor line the charts draw to 0

    Returns:
        Tuple of (latex_path, chart_path)
    """
    generator = BenchmarkReportGenerator(report_dir, resolver=resolver,
                                         is_zero_bit=is_zero_bit)
    return generator.generate_full_report(
        stats_file, model_name, crop_before_attack=crop_before_attack,
        containers=containers,
    )
