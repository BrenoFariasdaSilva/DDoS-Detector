// Streamlit mounts this component in a shadow root. Only text nodes receive result data.
export default function ({ parentElement, data }) {
    const { rows, metrics, ratios, dataset } = data;
    const storageKey = "ddos-detector:augmentation:metrics:v1";
    const natural = new Intl.Collator("en", {numeric: true, sensitivity: "base"});
    const sortKey = "ddos-detector:augmentation:sort:v1";
    const defaults = () => metrics.filter(m => m.index < 2);
    let selected = defaults();
    try {
        const saved = JSON.parse(localStorage.getItem(storageKey));
        if (Array.isArray(saved)) {
            const choices = [...new Set(saved)].map(id => metrics.find(m => m.field === id)).filter(Boolean);
            if (!saved.length || choices.length) selected = choices;
        }
    } catch { /* Storage can be disabled. */ }

    function add(parent, tag, text = "", style = "") {
        const node = document.createElement(tag);
        node.className = style;
        node.textContent = text;
        parent.append(node);
        return node;
    }
    function button(parent, label, action, title = label) {
        const node = add(parent, "button", label);
        node.type = "button";
        node.title = title;
        node.setAttribute("aria-label", title);
        node.onclick = action;
        return node;
    }
    function checkbox(parent, label, checked, action) {
        const wrap = add(parent, "label");
        const node = add(wrap, "input");
        node.type = "checkbox";
        node.checked = checked;
        node.onchange = () => action(node.checked);
        wrap.append(label);
        return node;
    }
    function menu(parent, title, options, empty) {
        const node = add(parent, "select");
        node.setAttribute("aria-label", title);
        if (empty) node.add(new Option(empty, ""));
        for (const value of options) node.add(new Option(value, value));
        node.onchange = () => render();
        return node;
    }
    const unique = i => [...new Set(rows.map(r => r.cells[i]))].sort(natural.compare);
    let active = "", direction = -1, page = 1, visible = ratios, filtered = [], columns = [];
    try {
        const saved = JSON.parse(sessionStorage.getItem(sortKey));
        if (saved && [1, -1].includes(saved.direction)) ({active, direction} = saved);
    } catch { /* The default order also works without browser storage. */ }
    parentElement.querySelector(".comparison")?.remove();
    const root = add(parentElement, "section", "", "comparison");
    const top = add(root, "div", "", "top");
    const intro = add(top, "div");
    add(intro, "h1", "Data augmentation × original training");
    const subtitle = add(intro, "p");
    const badge = add(top, "span", "", "tag");
    const cards = add(root, "div", "", "cards");
    const legend = add(root, "div", "", "legend");
    for (const [style, label] of [["up","▲ Improved vs 0%"],["down","▼ Decreased vs 0%"],
        ["same","＝ Unchanged"],["missing","— No matching result"]]) add(legend, "span", label, style);
    add(legend, "span", "Δ = augmented − baseline (absolute score units, seconds or samples)");
    const controls = add(root, "div", "", "controls");
    const search = add(controls, "input");
    search.type = "search";
    search.placeholder = "Search classifier / feature set…";
    search.setAttribute("aria-label", "Search");
    search.oninput = () => render();
    const run = menu(controls, "Run", unique(0), "All runs");
    const feature = menu(controls, "Feature set", unique(1), "All feature sets");
    const hp = menu(controls, "Hyperparameters", unique(4), "Default + optimized");
    const coverage = menu(controls, "Coverage", [], "All augmentation coverage");
    function updateCoverage() {
        const value = coverage.value;
        coverage.length = 1;
        for (const ratio of visible) coverage.add(new Option("With " + ratio + " result", ratio));
        coverage.add(new Option("With all selected ratios", "all"));
        if (visible.includes(value) || value === "all") coverage.value = value;
    }
    updateCoverage();
    button(controls, "Reset filters & sort", () => {
        for (const node of [search, run, feature, hp, coverage]) node.value = "";
        active = "";
        size.value = "100";
        visible = ratios;
        updateCoverage();
        ratioChecks.forEach(node => node.checked = true);
        choose(defaults());
    });
    const count = add(controls, "span", "", "count");
    count.setAttribute("role", "status");
    const tools = add(root, "div", "", "controls");
    const chooser = add(tools, "details");
    add(chooser, "summary", "Metrics / Columns");
    const panel = add(chooser, "div", "", "panel");
    const actions = add(panel, "div", "", "controls");
    button(actions, "Select all available", () => choose(metrics));
    button(actions, "Clear metrics", () => choose([]));
    button(actions, "Restore defaults", () => choose(defaults()), "Restore defaults");
    const list = add(panel, "div");
    const ratioMenu = add(tools, "details");
    add(ratioMenu, "summary", "Ratios");
    const ratioList = add(ratioMenu, "div", "", "panel");
    const ratioChecks = ratios.map(ratio => checkbox(ratioList, ratio, true, () => {
        visible = ratios.filter((_, i) => ratioChecks[i].checked);
        updateCoverage();
        render();
    }));
    if (!ratios.length) add(ratioList, "span", "No augmented results");
    for (const item of [chooser, ratioMenu]) {
        item.ontoggle = () => {
            if (item.open) (item === chooser ? ratioMenu : chooser).open = false;
        };
        item.onkeydown = event => {
            if (event.key === "Escape") {
                item.open = false;
                item.firstChild.focus();
            }
        };
    }
    button(tools, "Download filtered CSV", download);
    const wrapper = add(root, "div", "", "wrapper");
    wrapper.tabIndex = 0;
    const table = add(wrapper, "table");
    table.setAttribute("aria-label", "Original and augmented training results");
    const head = add(table, "thead");
    const body = add(table, "tbody");
    const footer = add(root, "div", "", "controls");
    add(footer, "span", "Rows per page");
    const size = menu(footer, "Rows per page", [25,50,100,250]);
    size.value = "100";
    const prev = button(footer, "Previous", () => render(page - 1));
    const position = add(footer, "span");
    const next = button(footer, "Next", () => render(page + 1));
    const coverageInfo = add(root, "details");
    add(coverageInfo, "summary", "Metric coverage and interpretation");
    const stats = add(coverageInfo, "div");
    add(coverageInfo, "p", "Lower FPR, FNR and times are preferable. Counts describe size. Times depend on hardware " +
        "and phase boundaries. Weighted recall can equal accuracy in single-label classification. " +
        "Per-class F1 requires named class alignment and is excluded. These observations do not establish causality.");
    function choose(values) {
        selected = values;
        try { localStorage.setItem(storageKey, JSON.stringify(values.map(m => m.field))); }
        catch { /* Keep the current view when storage is unavailable. */ }
        choices();
        render();
    }
    function choices() {
        list.replaceChildren();
        for (const m of [...selected, ...metrics.filter(m => !selected.includes(m))]) {
            const line = add(list, "div", "", "choice");
            const i = selected.indexOf(m);
            checkbox(line, m.label, i >= 0, checked => {
                choose(checked ? [...selected, m] : selected.filter(item => item !== m));
                const label = [...list.querySelectorAll("label")].find(node => node.textContent === m.label);
                label.querySelector("input").focus();
            });
            if (i < 0) continue;
            for (const step of [-1,1]) {
                const j = i + step;
                const name = "Move " + m.label + (step < 0 ? " up" : " down");
                button(line, step < 0 ? "↑" : "↓", () => {
                    const items = [...selected];
                    [items[i], items[j]] = [items[j], items[i]];
                    choose(items);
                    list.children[j].querySelector("input").focus();
                }, name).disabled = j < 0 || j >= selected.length;
            }
        }
    }

    function leaves() {
        const result = ["Run","Feature set","Features","Classifier","Hyperparameters"].map(
            (name, i) => ({name, get: row => row.cells[i]}));
        for (const m of selected) {
            const baseline = row => row.scores["0%"][m.index];
            result.push({name: m.short + " 0%", m, get: baseline});
            for (const ratio of visible) {
                const get = row => row.scores[ratio]?.[m.index] ?? null;
                const delta = row => get(row) == null || baseline(row) == null ? null : get(row) - baseline(row);
                const name = m.short + " " + ratio;
                result.push({name, m, get, delta}, {name: "Δ " + name, m, get: delta, delta});
            }
        }
        return result;
    }
    function headers() {
        head.replaceChildren();
        const groups = add(head, "tr");
        add(groups, "th", "EXPERIMENT IDENTITY").colSpan = 5;
        for (const m of selected) {
            const title = ["Weighted F1-score", "Accuracy"][m.index] || m.label;
            const unit = m.unit === "score" ? "" : " (" + m.unit + ")";
            add(groups, "th", (title + unit).toUpperCase()).colSpan = 1 + 2 * visible.length;
        }
        const sub = add(head, "tr");
        for (const col of columns) {
            const th = add(sub, "th");
            const current = col.name === active;
            const order = current ? -direction : col.m?.direction === 1 ? -1 : 1;
            th.scope = "col";
            th.setAttribute("aria-sort", current ? direction > 0 ? "ascending" : "descending" : "none");
            const control = button(th, col.name, () => {
                active = col.name;
                direction = order;
                render();
                head.querySelector('th:not([aria-sort="none"])[aria-sort] button').focus({preventScroll:true});
            }, col.name + (order > 0 ? " · Sort ascending" : " · Sort descending"));
            add(control, "span", current ? direction > 0 ? " ▲" : " ▼" : " ↕");
        }
    }
    function cell(tr, row, col) {
        const value = col.get(row);
        const {m, delta} = col;
        if (!m) {
            const text = col.name === "Feature set" ? value.replace(/ (Features|Components)$/, "") : value;
            add(tr, "td", text).title = row.source;
            return;
        }
        if (value === null) {
            add(tr, "td", "—", "missing").title = "Missing observation or unavailable metric";
            return;
        }
        const change = delta?.(row);
        const sign = change * m.direction;
        const style = !delta ? "baseline" : change == null || !m.direction ? "context" :
            sign > 0 ? "up" : sign < 0 ? "down" : "same";
        let text = value.toFixed(m.digits);
        if (col.get === delta) {
            if (value && Number(text) === 0) text = value.toExponential(2);
            if (value > 0) text = "+" + text;
        }
        if (delta && col.get !== delta && sign) text = (sign > 0 ? "▲ " : "▼ ") + text;
        const hint = ["Lower is preferable","Descriptive count","Higher is preferable"][m.direction + 1];
        add(tr, "td", text, "num " + style).title = col.name + " = " + value + " " + m.unit +
            (delta ? " · Δ " + (change ?? "unavailable") : "") + " · " + hint;
    }
    function summarize() {
        const runs = [...new Set(filtered.map(r => r.cells[0]))].sort(natural.compare);
        const scope = runs.length > 1 && runs.at(-1) - runs[0] === runs.length - 1 ?
            runs[0] + "–" + runs.at(-1) : runs.length > 8 ? runs.length + " selected" : runs.join(", ");
        badge.textContent = (runs.length ? "RUNS " + scope : "NO RUNS") + " · CANONICAL CACHE";
        subtitle.textContent = dataset + " · " + filtered.length + " original-only baselines · ordered by " +
            active + (direction < 0 ? " (descending)" : " (ascending)");
        count.textContent = filtered.length + " of " + rows.length + " rows";
        cards.replaceChildren();
        function card(label, value) {
            const node = add(cards, "div", "", "card");
            add(node, "span", label);
            add(node, "strong", value);
            return node;
        }
        card("Original baselines", filtered.length);
        for (const ratio of visible) card("Matched " + ratio, filtered.filter(r => r.scores[ratio]).length);
        const names = selected.map(m => m.index === 1 ? "ACC" : m.short);
        const summary = card("Metrics", names.length > 3 ? names.length + " selected" : names.join(" + ") || "Identity only");
        stats.replaceChildren();
        for (const m of selected) {
            const counts = ["0%", ...visible].map(ratio => {
                const valid = filtered.reduce((n,r) => n + (r.scores[ratio]?.[m.index] != null), 0);
                return ratio + " · " + valid + " valid / " + (filtered.length - valid) + " missing";
            });
            add(stats, "p", m.label + " — " + counts.join(" · "));
        }
        summary.title = [...stats.children].map(node => node.textContent).join("\n");
    }
    function render(requested = 1) {
        columns = leaves();
        let sort = columns.find(c => c.name === active);
        if (!sort) {
            sort = columns.find(c => c.m?.index === 0) || columns[5] || columns[0];
            active = sort.name;
            direction = sort.m ? -1 : 1;
        }
        try { sessionStorage.setItem(sortKey, JSON.stringify({active, direction})); }
        catch { /* Sorting remains available in memory. */ }
        const term = search.value.trim().toLowerCase();
        filtered = rows.filter(({cells, scores}) =>
            (!run.value || String(cells[0]) === run.value) &&
            (!feature.value || cells[1] === feature.value) &&
            (!hp.value || cells[4] === hp.value) &&
            (!coverage.value || (coverage.value === "all" ?
                visible.length && visible.every(r => scores[r]) : scores[coverage.value])) &&
            (cells[1] + " " + cells[3]).toLowerCase().includes(term));
        // Stable sort retains the server's complete identity order for ties in either direction.
        filtered.sort((left, right) => {
            const a = sort.get(left), b = sort.get(right);
            if (a == null || b == null) return Number(a == null) - Number(b == null);
            return direction * (typeof a === "number" ? a - b : natural.compare(a,b));
        });
        const limit = Number(size.value);
        const pages = Math.max(1, Math.ceil(filtered.length / limit));
        page = Math.max(1, Math.min(pages, requested));
        position.textContent = "Page " + page + " of " + pages;
        prev.disabled = page === 1;
        next.disabled = page === pages;
        headers();
        summarize();
        const fragment = document.createDocumentFragment();
        for (const row of filtered.slice((page - 1) * limit, page * limit)) {
            const tr = add(fragment, "tr");
            for (const col of columns) cell(tr, row, col);
        }
        body.replaceChildren(fragment);
        wrapper.scrollTop = 0;
    }
    function download() {
        // Mirror analytics.export_csv (BOM, CRLF, spreadsheet-safe text, raw numeric values).
        function field(value) {
            if (typeof value !== "string") return value ?? "";
            const safe = /^\s*[=+@-]|^[\t\r\n]/.test(value) ? "'" + value : value;
            return '"' + safe.replaceAll('"','""') + '"';
        }
        const labels = columns.map(({name,m,get,delta}) => {
            if (!m) return name;
            if (m.unit !== "score") return name + " (" + m.unit + ")";
            return name + (get === delta ? " (absolute score units)" : "");
        });
        const lines = ["\uFEFF", labels.map(field).join(",") + "\r\n"];
        for (const row of filtered) lines.push(columns.map(c => field(c.get(row))).join(",") + "\r\n");
        const link = document.createElement("a");
        link.href = URL.createObjectURL(new Blob(lines, {type:"text/csv;charset=utf-8"}));
        link.download = "augmentation-filtered.csv";
        link.click();
        setTimeout(() => URL.revokeObjectURL(link.href), 1000);
    }
    choices();
    render();
    return () => root.remove();
}
