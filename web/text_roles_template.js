import { app } from "../../scripts/app.js";
import { api } from "../../scripts/api.js";

const NODE_NAME = "text_Prompt_library";
const DATA_URL = "/apt_preset/text_roles_template/data";
const MAX_VARIABLES = 20;

const widget = (node, name) => node.widgets?.find((item) => item.name === name);
const setValue = (item, value, node) => {
    if (!item) return;
    item.value = value;
    item.callback?.(value, item, node);
};
const setOptions = (item, values) => {
    if (!item) return;
    const options = Array.isArray(values) && values.length ? values : ["None"];
    item.options = item.options || {};
    item.options.values = options;
    if (!options.includes(item.value)) item.value = options[0];
};
const resizeNode = (node) => {
    node.setSize([node.size[0], node.computeSize()[1]]);
    node.setDirtyCanvas(true, true);
};

async function readData() {
    const response = await api.fetchApi(DATA_URL, { cache: "no-store" });
    if (!response.ok) throw new Error(`HTTP ${response.status}`);
    return response.json();
}

function generalCategories(node, data) {
    return data.types?.[widget(node, "general_type")?.value]?.categories || {};
}

function applyGeneralType(node, data) {
    const categories = generalCategories(node, data);
    const names = Object.keys(categories);
    for (let index = 1; index <= MAX_VARIABLES; index++) {
        const input = widget(node, `general_value_${index}`);
        if (!input) continue;
        const category = names[index - 1];
        input.label = category ? `通用·${category}` : `通用${index}`;
        input.hidden = !category;
        setOptions(input, ["None", ...(category ? Object.keys(categories[category] || {}) : [])]);
        if (!category) setValue(input, "None", node);
    }
    resizeNode(node);
}

function appendGeneral(node, text) {
    const input = widget(node, "general_text");
    if (!input || !text) return;
    const lines = String(input.value || "").split("\n").filter((line) => line.trim());
    lines.push(text);
    input.value = lines.join("\n");
    input.callback?.(input.value, input, node);
}

function reorderWidgets(node) {
    const general = [];
    const special = [];
    const fixed = [];
    for (const item of node.widgets || []) {
        if (/^general_value_\d+$/.test(item.name)) general.push(item);
        else if (/^value_\d+$/.test(item.name)) special.push(item);
        else fixed.push(item);
    }
    const ordered = [];
    for (const item of fixed) {
        ordered.push(item);
        if (item.name === "general_text") ordered.push(...general);
        if (item.name === "template_preview") ordered.push(...special);
    }
    node.widgets.splice(0, node.widgets.length, ...ordered);
}

function syncWidgets(node, data) {
    const state = node.__textRolesState;
    state.syncing = true;
    setOptions(widget(node, "general_type"), ["None", ...(data.general_types || [])]);
    setOptions(widget(node, "special_type"), ["None", ...(data.special_types || [])]);
    applyGeneralType(node, data);
    applySpecialType(node, data, true);
    state.syncing = false;
}

function applySpecialType(node, data, keepTemplate = false) {
    const typeWidget = widget(node, "special_type");
    const templateWidget = widget(node, "template");
    const previewWidget = widget(node, "template_preview");
    const typeInfo = data.types?.[typeWidget?.value] || { templates: {}, categories: {} };
    const templateNames = Object.keys(typeInfo.templates || {});
    setOptions(templateWidget, ["None", ...templateNames]);
    // 切换类型后从 None 开始；载入已有工作流时恢复所选模板的预览。
    if (!keepTemplate) setValue(templateWidget, "None", node);
    const selectedTemplate = templateWidget?.value;
    const restoredPreview = keepTemplate && selectedTemplate !== "None"
        ? (typeInfo.templates?.[selectedTemplate] || "")
        : "";
    setValue(previewWidget, restoredPreview, node);
    applyVariables(node, typeInfo);
}

function applyVariables(node, typeInfo) {
    const preview = String(widget(node, "template_preview")?.value || "");
    const names = [];
    for (const match of preview.matchAll(/\{([^{}]+)\}/g)) {
        const name = match[1].trim();
        if (name && !names.includes(name)) names.push(name);
    }
    for (let index = 1; index <= MAX_VARIABLES; index++) {
        const input = widget(node, `value_${index}`);
        if (!input) continue;
        const category = names[index - 1];
        input.label = category ? `专属·${category}` : `名称${index}`;
        input.hidden = !category;
        const choices = category ? Object.keys(typeInfo.categories?.[category] || {}) : [];
        setOptions(input, ["None", ...choices]);
        if (!category) setValue(input, "None", node);
    }
    resizeNode(node);
}

function doubleHeight(item) {
    if (item?.computeLayoutSize) {
        const computeLayoutSize = item.computeLayoutSize.bind(item);
        item.computeLayoutSize = () => {
            const size = computeLayoutSize();
            return { ...size, minHeight: size.minHeight * 2 };
        };
    } else if (item) {
        const computeSize = item.computeSize?.bind(item);
        item.computeSize = (width) => {
            const size = computeSize?.(width) || [width, 100];
            return [size[0], size[1] * 2];
        };
    }
}

app.registerExtension({
    name: "apt.text_roles_template",
    async beforeRegisterNodeDef(nodeType, nodeData) {
        if (nodeData.name !== NODE_NAME) return;
        // 兼容旧的节点定义缓存，确保前端校验允许 None。
        for (const key of ["general_type", "special_type"]) {
            const spec = nodeData.input?.required?.[key];
            if (Array.isArray(spec?.[0]) && !spec[0].includes("None")) spec[0].unshift("None");
        }
        const originalCreated = nodeType.prototype.onNodeCreated;
        nodeType.prototype.onNodeCreated = function () {
            const result = originalCreated?.apply(this, arguments);
            const state = { data: { types: {}, general_types: [], special_types: [] }, syncing: false };
            this.__textRolesState = state;
            reorderWidgets(this);
            readData().then((data) => {
                state.data = data;
                syncWidgets(this, data);
            }).catch((error) => console.warn("[text_roles_template] 无法加载 CSV 数据", error));

            doubleHeight(widget(this, "general_text"));
            doubleHeight(widget(this, "template_preview"));

            const generalTypeInput = widget(this, "general_type");
            const generalTypeCallback = generalTypeInput?.callback;
            if (generalTypeInput) generalTypeInput.callback = (value, ...args) => {
                generalTypeCallback?.(value, ...args);
                state.syncing = true;
                applyGeneralType(this, state.data);
                state.syncing = false;
            };

            for (let index = 1; index <= MAX_VARIABLES; index++) {
                const input = widget(this, `general_value_${index}`);
                if (!input) continue;
                const originalCallback = input.callback;
                input.callback = (value, ...args) => {
                    originalCallback?.(value, ...args);
                    if (state.syncing || value === undefined) return;
                    const category = Object.keys(generalCategories(this, state.data))[index - 1];
                    const items = category ? generalCategories(this, state.data)[category] || {} : {};
                    const keys = Object.keys(items);
                    if (!keys.length) return;
                    const chosen = value === "None"
                        ? items[keys[Math.floor(Math.random() * keys.length)]]
                        : items[value];
                    if (value !== "None") input.value = "None";
                    appendGeneral(this, String(chosen || "").trim());
                };
            }

            const specialTypeInput = widget(this, "special_type");
            const specialTypeCallback = specialTypeInput?.callback;
            if (specialTypeInput) specialTypeInput.callback = (value, ...args) => {
                specialTypeCallback?.(value, ...args);
                applySpecialType(this, state.data);
            };
            const templateInput = widget(this, "template");
            const templateCallback = templateInput?.callback;
            if (templateInput) templateInput.callback = (value, ...args) => {
                templateCallback?.(value, ...args);
                const info = state.data.types?.[widget(this, "special_type")?.value] || { templates: {}, categories: {} };
                setValue(widget(this, "template_preview"), value === "None" ? "" : (info.templates?.[value] || ""), this);
                applyVariables(this, info);
            };
            const previewInput = widget(this, "template_preview");
            const previewCallback = previewInput?.callback;
            if (previewInput) previewInput.callback = (value, ...args) => {
                previewCallback?.(value, ...args);
                const info = state.data.types?.[widget(this, "special_type")?.value] || { categories: {} };
                applyVariables(this, info);
            };
            return result;
        };
        const originalConfigure = nodeType.prototype.onConfigure;
        nodeType.prototype.onConfigure = function () {
            const result = originalConfigure?.apply(this, arguments);
            if (this.__textRolesState?.data?.types) syncWidgets(this, this.__textRolesState.data);
            return result;
        };
    },
});
