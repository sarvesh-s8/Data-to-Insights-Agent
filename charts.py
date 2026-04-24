import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

DARK = {
    "paper_bgcolor": "rgba(0,0,0,0)",
    "plot_bgcolor":  "rgba(0,0,0,0)",
    "font_color":    "#ccc",
}



def render_insight_chart(chart_spec: dict, df: pd.DataFrame,
                          cols: dict, profile: dict):
    """
    Build and return a Plotly figure from a Claude-generated chart spec.
    Returns None if the chart type is 'none' or rendering fails.
    """
    ctype        = chart_spec.get("type", "none")
    title        = chart_spec.get("title", "")
    use_color    = chart_spec.get("color") is not None

    revenue_col  = cols["revenue"]
    group_col    = cols["group"]
    category_col = cols["category"]
    time_col     = cols["time"]

    if ctype == "none":
        return None

    try:
        if ctype == "line":
            data = df.groupby([time_col, group_col])[revenue_col].sum().reset_index()
            fig  = px.line(data, x=time_col, y=revenue_col,
                           color=group_col if use_color else None,
                           title=title, template="plotly_dark", markers=True)

        elif ctype == "area":
            data = df.groupby([time_col, group_col])[revenue_col].sum().reset_index()
            fig  = px.area(data, x=time_col, y=revenue_col,
                           color=group_col if use_color else None,
                           title=title, template="plotly_dark")

        elif ctype == "bar":
            data = (df.groupby(category_col)[revenue_col].sum()
                      .reset_index().sort_values(revenue_col))
            fig  = px.bar(data, x=revenue_col, y=category_col, orientation="h",
                          title=title, template="plotly_dark",
                          color=revenue_col, color_continuous_scale="Purples")
            fig.update_layout(coloraxis_showscale=False)

        elif ctype == "heatmap":
            pivot = (df.groupby([group_col, category_col])[revenue_col].sum()
                       .reset_index()
                       .pivot(index=group_col, columns=category_col, values=revenue_col))
            fig  = px.imshow(pivot, title=title, template="plotly_dark",
                             color_continuous_scale="Viridis", text_auto=".2s")

        elif ctype == "scatter":
            grp_total = df.groupby(group_col)[revenue_col].sum()
            growth    = pd.Series(profile.get("group_growth_pct", {})).astype(float)
            sdf       = pd.DataFrame({
                "group":   grp_total.index,
                "total":   grp_total.values,
                "growth":  [growth.get(str(g), 0) for g in grp_total.index],
            })
            fig = px.scatter(sdf, x="growth", y="total", text="group",
                             size="total", title=title, template="plotly_dark",
                             labels={"growth": "Growth % (first→last period)",
                                     "total":  f"Total {revenue_col}"})
            fig.update_traces(textposition="top center")

        elif ctype == "waterfall":
            pop = profile.get("trend", {}).get("period_over_period_changes", {})
            if not pop:
                return None
            periods = list(pop.keys())[-10:]
            changes = [pop[p] for p in periods]
            fig = go.Figure(go.Waterfall(
                x=periods, y=changes,
                connector={"line": {"color": "rgba(255,255,255,0.2)"}},
                increasing={"marker": {"color": "#4caf70"}},
                decreasing={"marker": {"color": "#e05252"}},
            ))
            fig.update_layout(title=title, template="plotly_dark")

        elif ctype == "stacked_bar":
            data = df.groupby([time_col, group_col])[revenue_col].sum().reset_index()
            fig  = px.bar(data, x=time_col, y=revenue_col, color=group_col,
                          title=title, template="plotly_dark", barmode="stack")

        else:
            return None

        fig.update_layout(**DARK, margin=dict(t=50, b=30, l=30, r=20))
        return fig

    except Exception as e:
        st.caption(f"Chart could not render: {e}")
        return None



def tab_trend(df: pd.DataFrame, cols: dict) -> None:
    """Tab 1 — Revenue trend over time with group filter and style toggle."""
    revenue_col = cols["revenue"]
    group_col   = cols["group"]
    time_col    = cols["time"]

    all_groups      = sorted(df[group_col].unique().tolist())
    selected_groups = st.multiselect(
        f"Filter by {group_col}", all_groups, default=all_groups, key="trend_groups"
    )
    chart_style = st.radio(
        "Chart style", ["Line", "Area", "Stacked 100%"],
        horizontal=True, key="trend_style"
    )

    filtered   = df[df[group_col].isin(selected_groups)] if selected_groups else df
    trend_data = filtered.groupby([time_col, group_col])[revenue_col].sum().reset_index()

    labels = {revenue_col: revenue_col.title(),
              time_col:    time_col.replace("_", " ").title()}

    if chart_style == "Line":
        fig = px.line(trend_data, x=time_col, y=revenue_col, color=group_col,
                      markers=True, template="plotly_dark",
                      title=f"{revenue_col.title()} over Time by {group_col.title()}",
                      labels=labels)
    elif chart_style == "Area":
        fig = px.area(trend_data, x=time_col, y=revenue_col, color=group_col,
                      template="plotly_dark",
                      title=f"{revenue_col.title()} over Time by {group_col.title()}",
                      labels=labels)
    else:
        fig = px.area(trend_data, x=time_col, y=revenue_col, color=group_col,
                      template="plotly_dark", groupnorm="fraction",
                      title="Revenue Share over Time (100% stacked)",
                      labels={revenue_col: "Share"})
        fig.update_layout(yaxis_tickformat=".0%")

    fig.update_layout(**DARK, hovermode="x unified",
                      legend=dict(orientation="h", y=-0.2))
    fig.update_traces(hovertemplate="%{y:,.0f}")
    st.plotly_chart(fig, use_container_width=True)


def tab_breakdown(df: pd.DataFrame, cols: dict) -> None:
    """Tab 2 — Bar breakdown by group or category with sort and % toggle."""
    revenue_col  = cols["revenue"]
    group_col    = cols["group"]
    category_col = cols["category"]

    b_col1, b_col2 = st.columns([1, 2])

    with b_col1:
        breakdown_by = st.radio("Break down by", [group_col, category_col],
                                key="breakdown_dim")
        sort_by      = st.radio("Sort", ["Total ↓", "Total ↑", "Name"],
                                key="sort_mode")
        show_as      = st.radio("Show as", ["Revenue", "% of Total"],
                                key="bar_mode")

    with b_col2:
        bd = df.groupby(breakdown_by)[revenue_col].sum().reset_index()

        if sort_by == "Total ↓":
            bd = bd.sort_values(revenue_col, ascending=True)
        elif sort_by == "Total ↑":
            bd = bd.sort_values(revenue_col, ascending=False)
        else:
            bd = bd.sort_values(breakdown_by)

        if show_as == "% of Total":
            bd["pct"] = bd[revenue_col] / bd[revenue_col].sum() * 100
            fig = px.bar(bd, x="pct", y=breakdown_by, orientation="h",
                         template="plotly_dark",
                         title=f"% of Total {revenue_col.title()} by {breakdown_by.title()}",
                         color="pct", color_continuous_scale="Purples",
                         text=bd["pct"].map(lambda x: f"{x:.1f}%"),
                         labels={"pct": "% of Total"})
        else:
            fig = px.bar(bd, x=revenue_col, y=breakdown_by, orientation="h",
                         template="plotly_dark",
                         title=f"Total {revenue_col.title()} by {breakdown_by.title()}",
                         color=revenue_col, color_continuous_scale="Blues",
                         text=bd[revenue_col].map(lambda x: f"${x:,.0f}"))

        fig.update_traces(textposition="outside")
        fig.update_layout(**DARK, coloraxis_showscale=False,
                          margin=dict(l=10, r=80, t=50, b=20))
        st.plotly_chart(fig, use_container_width=True)


def tab_heatmap(df: pd.DataFrame, cols: dict) -> None:
    """Tab 3 — Revenue (or units/returns) heatmap: group × category."""
    revenue_col  = cols["revenue"]
    group_col    = cols["group"]
    category_col = cols["category"]

    metric_options = [revenue_col]
    if cols.get("units"):   metric_options.append(cols["units"])
    if cols.get("returns"): metric_options.append(cols["returns"])

    hm_col1, hm_col2 = st.columns([1, 3])
    with hm_col1:
        hm_metric = st.selectbox("Metric", metric_options, key="hm_metric")
        hm_scale  = st.selectbox("Color scale",
                                  ["Viridis", "RdYlGn", "Blues", "Reds", "Plasma"],
                                  key="hm_scale")

    with hm_col2:
        pivot = (df.groupby([group_col, category_col])[hm_metric].sum()
                   .reset_index()
                   .pivot(index=group_col, columns=category_col, values=hm_metric))
        fig = px.imshow(pivot,
                        title=f"{hm_metric.title()}: {group_col.title()} × {category_col.title()}",
                        template="plotly_dark",
                        color_continuous_scale=hm_scale,
                        text_auto=".2s", aspect="auto")
        fig.update_layout(**DARK)
        fig.update_traces(
            hovertemplate=f"<b>%{{y}}</b> / <b>%{{x}}</b><br>{hm_metric}: %{{z:,.0f}}<extra></extra>"
        )
        st.plotly_chart(fig, use_container_width=True)


def tab_period_change(df: pd.DataFrame, cols: dict) -> None:
    """Tab 4 — Absolute revenue per period + period-over-period % change bars."""
    revenue_col = cols["revenue"]
    group_col   = cols["group"]
    time_col    = cols["time"]

    pop_group = st.selectbox(
        f"Filter by {group_col}",
        ["All"] + sorted(df[group_col].unique().tolist()),
        key="pop_grp"
    )
    pop_df   = df if pop_group == "All" else df[df[group_col] == pop_group]
    time_agg = pop_df.groupby(time_col)[revenue_col].sum().sort_index()
    periods  = [str(t) for t in time_agg.index]
    values   = time_agg.values.astype(float)

    if len(values) < 2:
        st.info("Need at least 2 time periods for this chart.")
        return

    changes   = [0.0] + [round((values[i] - values[i - 1]) / values[i - 1] * 100, 1)
                          for i in range(1, len(values))]
    change_df = pd.DataFrame({"period": periods, "revenue": values, "change_pct": changes})

    c_left, c_right = st.columns(2)

    with c_left:
        fig1 = px.bar(change_df, x="period", y="revenue",
                      title=f"Revenue per Period — {pop_group}",
                      template="plotly_dark",
                      color="revenue", color_continuous_scale="Blues",
                      labels={"revenue": revenue_col.title(), "period": "Period"})
        fig1.update_layout(**DARK, coloraxis_showscale=False)
        fig1.update_traces(hovertemplate="Period: %{x}<br>Revenue: $%{y:,.0f}<extra></extra>")
        st.plotly_chart(fig1, use_container_width=True)

    with c_right:
        bar_colors = ["#4caf70" if c >= 0 else "#e05252" for c in change_df["change_pct"][1:]]
        fig2 = go.Figure(go.Bar(
            x=periods[1:],
            y=change_df["change_pct"][1:].tolist(),
            marker_color=bar_colors,
            text=[f"{v:+.1f}%" for v in change_df["change_pct"][1:]],
            textposition="outside",
            hovertemplate="Period: %{x}<br>Change: %{y:+.1f}%<extra></extra>",
        ))
        fig2.add_hline(y=0, line_dash="dash", line_color="rgba(255,255,255,0.3)")
        fig2.update_layout(
            title=f"Period-over-Period Change (%) — {pop_group}",
            template="plotly_dark", **DARK,
            yaxis_title="Change %", xaxis_title="Period",
        )
        st.plotly_chart(fig2, use_container_width=True)


def tab_growth_bubble(df: pd.DataFrame, cols: dict) -> None:
    """Tab 5 — Bubble chart: growth % vs total revenue, sized by revenue."""
    revenue_col  = cols["revenue"]
    group_col    = cols["group"]
    category_col = cols["category"]
    time_col     = cols["time"]

    st.caption(
        f"Each bubble = one {group_col}. "
        f"X = growth over full period, Y = total {revenue_col}, size = total {revenue_col}."
    )

    grp_totals  = df.groupby(group_col)[revenue_col].sum()
    time_sorted = sorted(df[time_col].unique())

    if len(time_sorted) < 2:
        st.info("Need at least 2 time periods for this chart.")
        return

    first_rev = df[df[time_col] == time_sorted[0]].groupby(group_col)[revenue_col].sum()
    last_rev  = df[df[time_col] == time_sorted[-1]].groupby(group_col)[revenue_col].sum()
    growth    = ((last_rev - first_rev) / first_rev.replace(0, np.nan) * 100).round(1)

    # Colour by each group's top category
    cat_top = df.groupby([group_col, category_col])[revenue_col].sum().reset_index()
    cat_top = cat_top.loc[cat_top.groupby(group_col)[revenue_col].idxmax()]
    cat_map = dict(zip(cat_top[group_col], cat_top[category_col]))

    bubble_df = pd.DataFrame({
        "group":        grp_totals.index,
        "total":        grp_totals.values,
        "growth":       [float(growth.get(g, 0)) for g in grp_totals.index],
        "top_category": [cat_map.get(g, "") for g in grp_totals.index],
    })

    fig = px.scatter(
        bubble_df, x="growth", y="total",
        size="total", color="top_category",
        text="group", hover_name="group",
        template="plotly_dark",
        title=f"Growth vs Total {revenue_col.title()} by {group_col.title()}",
        labels={
            "growth":       "Growth % (first → last period)",
            "total":        f"Total {revenue_col.title()}",
            "top_category": f"Top {category_col.title()}",
        },
        size_max=60,
    )
    fig.update_traces(
        textposition="top center",
        hovertemplate="<b>%{hovertext}</b><br>Total: $%{y:,.0f}<br>Growth: %{x:+.1f}%<extra></extra>",
    )
    fig.add_vline(x=0,                  line_dash="dash", line_color="rgba(255,255,255,0.2)")
    fig.add_hline(y=grp_totals.mean(),  line_dash="dot",  line_color="rgba(255,255,255,0.2)",
                  annotation_text="avg revenue", annotation_position="right")
    fig.update_layout(**DARK, legend=dict(orientation="h", y=-0.25))
    st.plotly_chart(fig, use_container_width=True)
