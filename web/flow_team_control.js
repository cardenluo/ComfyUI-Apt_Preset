import { app } from "../../scripts/app.js";

const NODE_NAME = "flow_team_control";
const ALWAYS = 0;
const BYPASS = 4;
const TEXT_WIDGET = "group_names";
const SHOW_WIDGET = "显示组名称";
const TOGGLE_PROP = "flowTeamToggles";
const ARROW_HIT = 28;

function findWidget(node, name) {
    return node?.widgets?.find((w) => w?.name === name);
}

function getGroups() {
    const graphs = [app.canvas?.graph, app.graph].filter(Boolean);
    const groups = [];
    for (const graph of graphs) {
        for (const list of [graph.groups, graph._groups]) {
            for (const group of list || []) {
                if (!groups.includes(group)) groups.push(group);
            }
        }
    }
    return groups;
}

function normalizeName(value) {
    return String(value || "")
        .trim()
        .replace(/^(?:#|\[)?\d+\s*(?:[·•.、:：)\]]|\s-\s)\s*/, "")
        .replace(/\s+/g, " ")
        .trim()
        .toLowerCase();
}

function parseNames(value) {
    return String(value || "")
        .split(/[\r\n,，;；]+/)
        .map((s) => s.trim())
        .filter(Boolean);
}

function findGroup(title) {
    const key = normalizeName(title);
    if (!key) return null;
    const groups = getGroups();
    const exact = groups.find((group) => normalizeName(group.title) === key);
    if (exact) return exact;
    const partial = groups.filter((group) => {
        const candidate = normalizeName(group.title);
        return candidate && (candidate.includes(key) || key.includes(candidate));
    });
    return partial.length === 1 ? partial[0] : null;
}

function getGroupNodes(group) {
    if (!group) return [];
    group.recomputeInsideNodes?.();
    const nodes = new Set(group.nodes || []);
    for (const child of group._children || []) {
        if (child && typeof child.id === "number" && "mode" in child) nodes.add(child);
    }
    return [...nodes];
}

function groupEnabled(group) {
    const nodes = getGroupNodes(group);
    return !nodes.length || nodes.some((node) => node.mode === ALWAYS);
}

function removeWidget(node, widget) {
    const index = (node.widgets || []).indexOf(widget);
    if (index < 0) return;
    if (node.removeWidget) {
        try {
            node.removeWidget(widget);
            if (!node.widgets.includes(widget)) return;
        } catch (e) {}
        try {
            node.removeWidget(index);
            if (!node.widgets.includes(widget)) return;
        } catch (e) {}
    }
    widget.inputEl?.remove();
    node.widgets.splice(index, 1);
}

function setTextHidden(input, hidden) {
    input.hidden = hidden;
    input.options = input.options || {};
    input.options.hidden = hidden;
}

function focusGroup(group) {
    const canvas = app.canvas;
    if (!canvas || !group) return;
    canvas.centerOnNode?.(group);
    const size = group._size || group.size;
    const currentZoom = canvas.ds?.scale || 1;
    if (size && canvas.canvas && size[0] > 0 && size[1] > 0) {
        const zoom = Math.min(currentZoom, canvas.canvas.width / size[0] - 0.02, canvas.canvas.height / size[1] - 0.02);
        if (Number.isFinite(zoom) && zoom > 0) {
            canvas.setZoom?.(zoom, [canvas.canvas.width / 2, canvas.canvas.height / 2]);
        }
    }
    canvas.setDirty?.(true, true);
}

function drawArrow(ctx, width, y, height) {
    const left = width - ARROW_HIT;
    const right = width - 1;
    const midY = y + height * 0.5;
    ctx.save();
    ctx.strokeStyle = "#555";
    ctx.beginPath();
    ctx.moveTo(left, y);
    ctx.lineTo(left, y + height);
    ctx.stroke();
    ctx.fillStyle = "#89A";
    ctx.strokeStyle = "#89A";
    ctx.lineJoin = "round";
    ctx.lineCap = "round";
    ctx.fill(new Path2D(`M ${right - 7} ${midY} l -7 6 v -3 h -7 v -6 h 7 v -3 z`));
    ctx.stroke(new Path2D(`M ${right - 7} ${midY} l -7 6 v -3 h -7 v -6 h 7 v -3 z`));
    ctx.restore();
}

function installArrowDraw(node) {
    if (node.__flowTeamArrowDraw) return;
    const original = node.drawWidgets;
    if (typeof original !== "function") return;
    node.__flowTeamArrowDraw = true;
    node.drawWidgets = function (...args) {
        node.__flowTeamCanvasDrawAt = Date.now();
        const width = this.renderingSize?.[0] || this.size?.[0] || 0;
        const adjusted = [];
        for (const w of this.widgets || []) {
            if (w.__flowTeamGroup) {
                adjusted.push([w, w.width]);
                w.width = width - ARROW_HIT;
            }
        }
        const result = original.apply(this, args);
        for (const [w, oldWidth] of adjusted) {
            if (oldWidth === undefined) delete w.width;
            else w.width = oldWidth;
        }
        const ctx = args[0];
        if (!ctx || typeof ctx.save !== "function" || args[1]?.lowQuality) return result;
        for (const w of this.widgets || []) {
            if (!w.__flowTeamGroup) continue;
            const y = typeof w.y === "number" ? w.y : w.last_y;
            if (typeof y !== "number") continue;
            drawArrow(ctx, width, y, w.height || 24);
        }
        return result;
    };
}

function findWidgetRow(card, title) {
    const key = String(title || "").replace(/\s+/g, " ").trim();
    const walker = document.createTreeWalker(card, NodeFilter.SHOW_TEXT);
    let text;
    while ((text = walker.nextNode())) {
        if (String(text.textContent || "").replace(/\s+/g, " ").trim() !== key) continue;
        let el = text.parentElement;
        for (let i = 0; i < 5 && el && el !== card; i++) {
            if (el.querySelector("input, [role=switch], button")) return el;
            el = el.parentElement;
        }
        return text.parentElement;
    }
    return null;
}

function injectVueArrows(node) {
    if (typeof document === "undefined" || !node.id) return false;
    if (Date.now() - (node.__flowTeamCanvasDrawAt || 0) < 1500) return false;
    const card = document.querySelector(`[data-node-id="${CSS.escape(String(node.id))}"]`);
    if (!card) return false;
    const titles = (node.widgets || []).filter((w) => w.__flowTeamGroup).map((w) => w.__flowTeamGroup);
    const arrows = [...card.querySelectorAll(".flow-team-nav-arrow")];
    for (const el of arrows) {
        if (!titles.includes(el.dataset.group)) el.remove();
    }
    const injected = new Set(arrows.map((el) => el.dataset.group).filter((g) => titles.includes(g)));
    for (const title of titles) {
        if (injected.has(title)) continue;
        const row = findWidgetRow(card, title);
        if (!row) continue;
        if (getComputedStyle(row).position === "static") row.style.position = "relative";
        row.style.paddingRight = "26px";
        const btn = document.createElement("button");
        btn.type = "button";
        btn.className = "flow-team-nav-arrow";
        btn.dataset.group = title;
        btn.textContent = "➡";
        btn.style.cssText = "position:absolute;right:0;top:50%;transform:translateY(-50%);border:0;background:transparent;color:#89A;cursor:pointer;padding:0 4px;font-size:12px;line-height:1;z-index:5;";
        btn.addEventListener("pointerdown", (e) => { e.stopPropagation(); e.preventDefault(); });
        btn.addEventListener("click", (e) => { e.stopPropagation(); e.preventDefault(); focusGroup(findGroup(title)); });
        row.appendChild(btn);
    }
    return true;
}

function applyGroupState(controller, group, enabled) {
    const mode = enabled ? ALWAYS : BYPASS;
    for (const node of getGroupNodes(group)) {
        if (node === controller) continue;
        node.mode = mode;
        node.setDirtyCanvas?.(true, false);
    }
    app.graph?.setDirtyCanvas?.(true, true);
}

function syncState(node) {
    const saved = (node.properties[TOGGLE_PROP] = node.properties[TOGGLE_PROP] || {});
    const input = findWidget(node, TEXT_WIDGET);
    const titles = [...new Set(parseNames(input?.value).map((name) => {
        const group = findGroup(name);
        return group ? String(group.title).trim() : null;
    }).filter(Boolean))];

    if (node.__flowTeamTitles?.join("\n") !== titles.join("\n")) {
        for (const w of [...(node.widgets || [])]) {
            if (w.__flowTeamGroup || (typeof w.name === "string" && w.name.startsWith("Enable "))) {
                removeWidget(node, w);
            }
        }
        titles.forEach((title) => {
            const toggle = node.addWidget("toggle", title, true, () => {
                const enabled = !!toggle.value;
                saved[title] = enabled;
                applyGroupState(node, findGroup(title), enabled);
                node.__flowTeamSignature = stateSignature(node);
                node.setDirtyCanvas?.(true, true);
            }, { serialize: false });
            toggle.__flowTeamGroup = title;
            toggle.onPointerDown = (pointer, target, canvas) => {
                const mouse = canvas?.graph_mouse || [];
                const width = target.renderingSize?.[0] || target.size?.[0] || 0;
                if (mouse[0] - target.pos[0] >= width - ARROW_HIT) {
                    focusGroup(findGroup(title));
                    return true;
                }
                return false;
            };
        });
        node.__flowTeamTitles = [...titles];
    }

    for (const title of titles) {
        const enabled = groupEnabled(findGroup(title));
        const toggle = (node.widgets || []).find((w) => w.__flowTeamGroup === title);
        if (toggle) toggle.value = enabled;
        saved[title] = enabled;
    }
    for (const key of Object.keys(saved)) {
        if (!titles.includes(key)) delete saved[key];
    }

    const show = findWidget(node, SHOW_WIDGET);
    if (input) {
        setTextHidden(input, !show?.value);
        const toggles = (node.widgets || []).filter((w) => w.__flowTeamGroup);
        node.widgets.splice(0, node.widgets.length, ...toggles, show, input);
    }
    const size = node.computeSize?.();
    if (size) {
        node.setSize?.([Math.max(node.size?.[0] || 0, size[0]), size[1]]);
    }
    installArrowDraw(node);
    refreshVueArrows(node);
    node.setDirtyCanvas?.(true, true);
}

function refreshVueArrows(node) {
    injectVueArrows(node);
}

function captureGroups(node) {
    const input = findWidget(node, TEXT_WIDGET);
    if (!input) return;
    const text = getGroups()
        .map((group) => String(group.title || "").trim())
        .filter(Boolean)
        .join("\n");
    if (typeof input.setValue === "function") {
        input.setValue(text);
    } else {
        input.value = text;
        input.callback?.();
    }
}

function applyShow(node) {
    const show = findWidget(node, SHOW_WIDGET);
    const input = findWidget(node, TEXT_WIDGET);
    if (!show || !input) return;
    setTextHidden(input, !show.value);
    if (show.value && !String(input.value || "").trim()) {
        captureGroups(node);
    }
    syncState(node);
    node.__flowTeamShow = !!show.value;
}

function stateSignature(node) {
    const input = findWidget(node, TEXT_WIDGET);
    const show = findWidget(node, SHOW_WIDGET);
    const groups = getGroups().map((g) => {
        const nodes = getGroupNodes(g);
        const active = !nodes.length || nodes.some((n) => n.mode === ALWAYS) ? 1 : 0;
        return `${normalizeName(g.title)}:${nodes.length}:${active}`;
    });
    return `${!!show?.value}|${String(input?.value || "")}|${groups.join(";")}`;
}

function install(node) {
    if (node.__flowTeamControlInstalled) return;
    node.__flowTeamControlInstalled = true;
    const input = findWidget(node, TEXT_WIDGET);
    if (!input) return;
    node.properties[TOGGLE_PROP] = node.properties[TOGGLE_PROP] || {};
    const prev = input.callback;
    input.callback = function (...args) {
        const result = prev?.apply(this, args);
        syncState(node);
        node.__flowTeamSignature = stateSignature(node);
        return result;
    };
    const show = node.addWidget("toggle", SHOW_WIDGET, false, () => {
        applyShow(node);
        node.__flowTeamSignature = stateSignature(node);
    }, { serialize: true });
    node.widgets.splice(0, 0, show);
    syncState(node);
    node.__flowTeamShow = !!show.value;
    node.__flowTeamSignature = stateSignature(node);
}

let polling = false;
function watchGraph() {
    if (polling) return;
    polling = true;
    setInterval(() => {
        for (const node of app.graph?._nodes || app.graph?.nodes || []) {
            if (!node.__flowTeamControlInstalled) continue;
            refreshVueArrows(node);
            const show = !!findWidget(node, SHOW_WIDGET)?.value;
            if (show !== node.__flowTeamShow) {
                applyShow(node);
                node.__flowTeamSignature = stateSignature(node);
                continue;
            }
            const signature = stateSignature(node);
            if (signature !== node.__flowTeamSignature) {
                node.__flowTeamSignature = signature;
                syncState(node);
            }
        }
    }, 500);
}

app.registerExtension({
    name: "AptPreset.flowTeamControl",
    beforeRegisterNodeDef(nodeType, nodeData) {
        if (nodeData?.name !== NODE_NAME) return;
        const originalCreated = nodeType.prototype.onNodeCreated;
        nodeType.prototype.onNodeCreated = function () {
            const result = originalCreated?.apply(this, arguments);
            install(this);
            watchGraph();
            return result;
        };
        const originalConfigured = nodeType.prototype.onConfigure;
        nodeType.prototype.onConfigure = function (info) {
            install(this);
            const values = info?.widgets_values;
            if (Array.isArray(values) && typeof values[0] === "string") {
                info = { ...info, widgets_values: [false, values[0], ...values.slice(1)] };
            }
            const result = originalConfigured?.call(this, info);
            applyShow(this);
            this.__flowTeamSignature = stateSignature(this);
            watchGraph();
            return result;
        };
    },
});
