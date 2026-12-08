"""Rich rendering for the ``evaluate`` command."""

from __future__ import annotations

from typing import Any

from rich.console import Console
from rich.markup import escape
from rich.panel import Panel
from rich.table import Table

# --------------------------------------------------------------------------- #
# Public API                                                                  #
# --------------------------------------------------------------------------- #


def render_evaluation(console: Console, result: dict[str, Any]) -> None:
    """Render the deterministic output of :func:`tools.evaluation.evaluate`."""
    console.print(_summary_panel(result))

    metrics = result.get("metrics", {})
    if metrics:
        console.print()
        console.print(_metrics_table(metrics, result.get("task")))

    reference = result.get("accuracy_reference")
    if reference:
        console.print(
            f"Test majority-class share: {reference['test_majority_share']:.2%} "
            f"({reference['scored_rows']} scored rows)"
        )
        if "baseline_accuracy" in reference:
            label = escape(repr(reference["training_majority_label"]))
            console.print(
                f"Training-majority baseline accuracy: {reference['baseline_accuracy']:.2%} "
                f"(always predicts {label})"
            )
        else:
            console.print(f"Training-majority baseline not checked: {reference['reason']}")

    for name, check in result.get("split_checks", {}).items():
        status = check["status"].replace("_", " ")
        console.print(f"{name} ({status}): {escape(check['detail'])}")

    task = result.get("task")
    if task == "binary_classification":
        _render_binary_extras(console, result)
    elif task == "multiclass_classification":
        _render_multiclass_extras(console, result)
    elif task == "regression":
        _render_regression_extras(console, result)

    hard = result.get("hard_examples") or []
    if hard:
        console.print()
        console.print(_hard_examples_table(hard, task))

    warnings = result.get("warnings") or []
    if warnings:
        console.print()
        console.print("[yellow]⚠ Warnings[/yellow]")
        for w in warnings:
            console.print(f"  • {w}")
    else:
        console.print()
        console.print("[green]✓ No evaluation warnings.[/green]")

    investigation = result.get("leakage_investigation")
    if investigation:
        console.print()
        console.print(_leakage_evidence_panel(investigation))


# --------------------------------------------------------------------------- #
# Sections                                                                    #
# --------------------------------------------------------------------------- #


def render_evaluation_interpretation(
    console: Console,
    interpretation: dict[str, Any],
) -> None:
    """Render the evaluate interpreter (LLM layer) output.

    This narrator is **not** the contract narrator. It is a pure prose
    reasoner: no evidence-bound enum, no post-validation, only a shape check
    on the keys it returns — and it is handed the whole evaluation result,
    which includes the leakage evidence. The CLI prints it directly above the
    contract panel, so without a marker the reader meets unverified commentary
    on the evidence first and the verified findings second, in the same
    register.

    The guarantee covers the contract panel's citation and claim channels and
    nothing else. Since this panel cannot be deleted (it is a shipped
    feature), the renderer's job is to make the partition legible: caution
    colour rather than the success colour, and the verification status stated
    in words rather than implied by styling.
    """
    assessment = interpretation.get("assessment")
    if assessment:
        console.print()
        console.print(
            Panel.fit(
                assessment,
                title="🧠 Assessment [dim](model prose — NOT verified)[/dim]",
                border_style="yellow",
            )
        )

    # One plain sentence, because styling alone does not survive a colour-blind
    # reader, a piped terminal, or a screenshot pasted into a bug report.
    if any(
        interpretation.get(key) for key in ("assessment", "strengths", "weaknesses", "next_steps")
    ):
        console.print(
            "[dim yellow]  No contract governs this section: it is not verified against the "
            "deterministic evidence, and any column or number in it may be invented. The "
            "verified findings are in the leakage-investigator panel below.[/dim yellow]"
        )

    strengths = interpretation.get("strengths") or []
    if strengths:
        console.print()
        console.print("[bold]✓ Strengths[/bold] [dim](not verified)[/dim]")
        for item in strengths:
            console.print(f"  • {item}")

    weaknesses = interpretation.get("weaknesses") or []
    if weaknesses:
        console.print()
        console.print("[red]✗ Weaknesses[/red] [dim](not verified)[/dim]")
        for item in weaknesses:
            console.print(f"  • {item}")

    next_steps = interpretation.get("next_steps") or []
    if next_steps:
        console.print()
        console.print("[cyan]🚀 Next steps[/cyan] [dim](not verified)[/dim]")
        for item in next_steps:
            console.print(f"  • {item}")


def _summary_panel(result: dict[str, Any]) -> Panel:
    cols = result.get("columns") or {}
    body = (
        f"Task:    [bold]{_format_task(result.get('task'))}[/bold]\n"
        f"Rows:    {result.get('rows', 0):,}\n"
        f"y_true:  [cyan]{cols.get('y_true', '—')}[/cyan]\n"
        f"y_pred:  [cyan]{cols.get('y_pred') or '—'}[/cyan]"
    )
    if cols.get("y_prob"):
        body += f"\ny_prob:  [cyan]{cols['y_prob']}[/cyan]"
    return Panel.fit(body, title="📊 Evaluation", border_style="cyan")


def _metrics_table(metrics: dict[str, Any], task: str | None) -> Table:
    table = Table(
        title="Metrics",
        show_header=True,
        header_style="bold magenta",
        title_justify="left",
    )
    table.add_column("Metric", style="bold")
    table.add_column("Value", justify="right")
    for name, value in metrics.items():
        table.add_row(name, _format_number(value))
    return table


def _render_binary_extras(console: Console, result: dict[str, Any]) -> None:
    if result.get("per_class"):
        console.print()
        console.print(_per_class_table(result["per_class"]))

    cm = result.get("confusion_matrix")
    if cm:
        console.print()
        console.print(
            _binary_confusion_panel(
                cm, result.get("positive_label"), result.get("negative_label", "not")
            )
        )

    sweep = result.get("threshold_sweep") or []
    if sweep:
        console.print()
        console.print(_threshold_sweep_table(sweep, result.get("best_threshold")))


def _binary_confusion_panel(
    cm: dict[str, int], positive_label: Any, negative_label: Any = "not"
) -> Panel:
    pos, neg = str(positive_label), str(negative_label)
    w = max(6, len(pos), len(neg))
    body = escape(
        f"{'':>{w + 10}}Predicted\n"
        f"{'':>{w + 10}}{pos:>{w}}  {neg:>{w}}\n"
        f" Actual {pos:>{w}}  {cm['tp']:>{w}}  {cm['fn']:>{w}}\n"
        f"        {neg:>{w}}  {cm['fp']:>{w}}  {cm['tn']:>{w}}"
    )
    return Panel.fit(
        f"[white]{body}[/white]",
        title="Confusion matrix",
        border_style="magenta",
    )


def _threshold_sweep_table(
    sweep: list[dict[str, float]],
    best: dict[str, float] | None,
) -> Table:
    table = Table(
        title="Threshold sweep",
        show_header=True,
        header_style="bold magenta",
        title_justify="left",
    )
    table.add_column("Threshold", justify="right")
    table.add_column("Precision", justify="right")
    table.add_column("Recall", justify="right")
    table.add_column("F1", justify="right")
    best_thr = best["threshold"] if best else None
    for row in sweep:
        is_best = (best_thr is not None) and row["threshold"] == best_thr
        thr_cell = _format_number(row["threshold"])
        prec_cell = _format_number(row["precision"])
        rec_cell = _format_number(row["recall"])
        f1_cell = _format_number(row["f1"])
        if is_best:
            thr_cell = f"[green]{thr_cell}[/green]"
            f1_cell = f"[green]{f1_cell} ★[/green]"
        table.add_row(thr_cell, prec_cell, rec_cell, f1_cell)
    return table


def _render_multiclass_extras(console: Console, result: dict[str, Any]) -> None:
    per_class = result.get("per_class") or []
    if per_class:
        console.print()
        console.print(_per_class_table(per_class))

    cm = result.get("confusion_matrix")
    labels = result.get("labels") or []
    if cm and labels and len(labels) <= 8:
        console.print()
        console.print(_multiclass_confusion_table(cm, labels))


def _per_class_table(per_class: list[dict[str, Any]]) -> Table:
    table = Table(
        title="Per-class metrics",
        show_header=True,
        header_style="bold magenta",
        title_justify="left",
    )
    table.add_column("Label", style="bold")
    table.add_column("Precision", justify="right")
    table.add_column("Recall", justify="right")
    table.add_column("F1", justify="right")
    table.add_column("Support", justify="right")
    for row in per_class:
        table.add_row(
            str(row.get("label", "—")),
            _format_number(row.get("precision", 0)),
            _format_number(row.get("recall", 0)),
            _format_number(row.get("f1", 0)),
            str(row.get("support", 0)),
        )
    return table


def _multiclass_confusion_table(
    cm: list[list[int]],
    labels: list[Any],
) -> Table:
    table = Table(
        title="Confusion matrix",
        show_header=True,
        header_style="bold magenta",
        title_justify="left",
    )
    table.add_column("True \\ Pred", style="bold")
    for label in labels:
        table.add_column(str(label), justify="right")
    for i, row in enumerate(cm):
        cells = [str(labels[i])] + [str(int(v)) for v in row]
        table.add_row(*cells)
    return table


def _render_regression_extras(console: Console, result: dict[str, Any]) -> None:
    residuals = result.get("residuals")
    if residuals:
        body = (
            f"Mean:   {_format_number(residuals.get('mean', 0))}\n"
            f"Std:    {_format_number(residuals.get('std', 0))}\n"
            f"Min:    {_format_number(residuals.get('min', 0))}\n"
            f"Max:    {_format_number(residuals.get('max', 0))}\n"
            f"Count:  {residuals.get('count', 0):,}"
        )
        console.print()
        console.print(Panel.fit(body, title="Residuals", border_style="magenta"))


def _hard_examples_table(
    hard: list[dict[str, Any]],
    task: str | None,
) -> Table:
    table = Table(
        title="Hard examples (top-k worst)",
        show_header=True,
        header_style="bold magenta",
        title_justify="left",
    )
    table.add_column("#", justify="right")
    table.add_column("True")
    table.add_column("Pred")
    if task == "binary_classification":
        table.add_column("Prob", justify="right")
    elif task == "regression":
        table.add_column("Residual", justify="right")
    for example in hard:
        cells = [
            str(example.get("row_index", "—")),
            str(example.get("true_label", example.get("y_true", "—"))),
            str(example.get("predicted_label", example.get("y_pred", "—"))),
        ]
        if task == "binary_classification":
            prob = example.get("probability")
            cells.append("—" if prob is None else _format_number(prob))
        elif task == "regression":
            cells.append(_format_number(example.get("residual", 0)))
        table.add_row(*cells)
    return table


# --------------------------------------------------------------------------- #
# Formatting                                                                  #
# --------------------------------------------------------------------------- #


def _format_task(value: str | None) -> str:
    if not value:
        return "unknown"
    return value.replace("_", " ")


def _format_number(value: float | int) -> str:
    if value == 0:
        return "0"
    if not isinstance(value, (int, float)):
        return str(value)
    magnitude = abs(value)
    if magnitude >= 1000:
        return f"{value:,.2f}"
    if magnitude >= 1:
        return f"{value:.4f}".rstrip("0").rstrip(".") or "0"
    if magnitude >= 0.0001:
        return f"{value:.4f}".rstrip("0").rstrip(".") or "0"
    return f"{value:.2e}"


# --------------------------------------------------------------------------- #
# Leakage investigation (v0.7.0)                                              #
# --------------------------------------------------------------------------- #


def _leakage_evidence_panel(investigation: dict[str, Any]) -> Panel:
    """Render the deterministic leakage-evidence dict as a red-bordered panel.

    Always rendered when the smell threshold fires — this is the
    "facts" panel. The optional ``--llm`` narration is rendered
    separately by :func:`render_leakage_narration`.
    """
    lines: list[str] = []
    smell = investigation.get("suspicious_metric")
    if smell:
        lines.append(
            f"[bold red]Suspicious metric:[/bold red] {escape(str(smell.get('name')))} = "
            f"{escape(str(smell.get('value')))}"
        )
    candidates = investigation.get("candidate_leak_columns") or []
    if candidates:
        # Column names come from the user's data; a header like "[green]x"
        # must print as text, not restyle the panel.
        names = ", ".join(escape(str(c)) for c in candidates)
        lines.append(f"[bold]Candidate leak columns:[/bold] {names}")
    else:
        lines.append("[dim]No column correlates ≥ 0.99 with the target.[/dim]")

    match_rate = investigation.get("perfect_match_rate")
    if match_rate is not None:
        rate_pct = match_rate * 100
        colour = "red" if match_rate >= 0.95 else "yellow" if match_rate >= 0.5 else "dim"
        lines.append(f"[{colour}]y_pred == y_true match rate:[/{colour}] {rate_pct:.1f}%")

    correlations = investigation.get("target_feature_correlations") or []
    if correlations:
        lines.append("\n[bold]Top correlations with target:[/bold]")
        for entry in correlations[:5]:
            feature = escape(str(entry["feature"]))
            method = escape(str(entry["method"]))
            lines.append(f"  • {feature:<30} r={entry['correlation']:+.4f} ({method})")

    if not investigation.get("trustworthy_sample_size"):
        lines.append(
            f"\n[yellow]⚠ Sample size {investigation.get('row_count')} "
            "is below the trustworthiness threshold.[/yellow]"
        )

    body = "\n".join(lines)
    return Panel(
        body,
        title="🔬 Leakage investigation — evidence",
        border_style="red",
    )


def render_leakage_narration(
    console: Console,
    narration: dict[str, Any],
) -> None:
    """Render the optional ``--llm`` leakage investigator output."""
    if narration.get("aborted"):
        console.print(
            Panel(
                "[bold yellow]No narration[/bold yellow] [dim yellow](contract: no admissible "
                "answer)[/dim yellow]\n[yellow]The narrator did not return a valid answer "
                "within the retry budget. Nothing it produced is shown; the evidence panel "
                "above is the result.[/yellow]",
                title="🔍 Leakage investigator (Claude)",
                border_style="yellow",
            )
        )
        return
    verdict = narration.get("verdict", "cannot_determine")
    confidence = narration.get("confidence", "cannot_determine")
    verdict_colour = {
        "leakage_likely": "bold red",
        "leakage_uncertain": "yellow",
        "score_legitimate": "green",
        "cannot_determine": "dim",
    }.get(verdict, "white")

    lines: list[str] = []
    lines.append(
        f"[bold]Verdict:[/bold] [{verdict_colour}]{escape(str(verdict))}[/{verdict_colour}]   "
        f"[dim]confidence: {escape(str(confidence))}[/dim]"
    )

    # Contract status, before the findings, because both flags qualify
    # everything below them.
    #
    # These are deterministic facts from the verifier, not model output, and
    # until now they reached a dict key and stopped. The omission flag in
    # particular is the entire user-facing consequence of the repair
    # asymmetry: an unsound entity or value can be deleted, so the response
    # is repaired silently and correctly; an omission cannot be repaired by
    # deletion, because the repair would have to *add* a reference the
    # narrator did not produce. Flagging is the only admissible remedy, and a
    # flag nobody renders is not a remedy.
    if narration.get("omitted_critical_evidence"):
        # Name the anchor whenever the contract carried it out. A warning that
        # says only "the top-ranked column" leaves the reader to re-derive
        # which column that was from the evidence panel by hand; the verifier
        # already knows, because the anchor is what it checked against.
        anchor = narration.get("critical_column")
        target = (
            f"the top-ranked candidate leak column '{escape(str(anchor))}'"
            if anchor
            else "the top-ranked candidate leak column"
        )
        lines.append(
            "\n[bold yellow]⚠ Incomplete[/bold yellow] [dim yellow](contract: completeness "
            "violation)[/dim yellow]\n"
            f"[yellow]  The narrator committed to a verdict without addressing {target}. "
            "This cannot be repaired by deletion, so it is flagged rather than fixed: read "
            "the evidence panel above in full — the findings below are incomplete.[/yellow]"
        )
    if narration.get("had_unrecoverable_violation"):
        lines.append(
            "\n[bold yellow]⚠ Content stripped[/bold yellow] [dim yellow](contract: soundness "
            "violation)[/dim yellow]\n"
            "[yellow]  The narrator cited a column or quoted a value that the evidence does "
            "not contain, and it did not survive the corrective retry. Those items were "
            "stripped from this panel. What remains is sound, but this response required "
            "repair.[/yellow]"
        )

    # Verified content first. The contract checks the cited columns and
    # the structured claims; it does not check the narrator's prose or
    # its suggested checks, which are passed through as written. Leading
    # with the prose put the one unverified sentence at the top of the
    # panel and the verified findings below it, which is the opposite of
    # what the guarantee supports.
    cited = narration.get("evidence_cited") or []
    if cited:
        lines.append("\n[bold]Evidence cited[/bold] [dim](verified against the evidence)[/dim]")
        for e in cited:
            lines.append(f"  • {escape(str(e))}")

    claims = narration.get("claims") or []
    if claims:
        lines.append("\n[bold]Claims[/bold] [dim](values verified against the evidence)[/dim]")
        for c in claims:
            col = c.get("column", "—")
            stat = c.get("statistic", "—")
            val = c.get("value", "—")
            lines.append(f"  • {escape(str(col))}: {escape(str(stat))} = {escape(str(val))}")

    hypothesis = narration.get("primary_hypothesis", "").strip()
    if hypothesis:
        lines.append(
            "\n[bold]Hypothesis[/bold] [dim yellow](model prose — NOT verified; "
            "names and numbers here may not be in the evidence)[/dim yellow]"
        )
        lines.append(f"[dim]{escape(hypothesis)}[/dim]")

    checks = narration.get("recommended_checks") or []
    if checks:
        lines.append("\n[bold]Recommended manual checks[/bold] [dim](not verified)[/dim]")
        for i, c in enumerate(checks, 1):
            lines.append(f"  [dim]{i}. {escape(str(c))}[/dim]")

    console.print(
        Panel(
            "\n".join(lines).strip(),
            title="🔍 Leakage investigator (Claude)",
            border_style="magenta",
        )
    )
