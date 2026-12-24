import { app } from "../../scripts/app.js";
import { api } from "../../scripts/api.js";

const NODE_NAME = "text_Prompt_library";
const DATA_URL = "/apt_preset/text_roles_template/data";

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

async function readData() {
    const response = await api.fetchApi(DATA_URL, { cache: "no-store" });
    if (!response.ok) throw new Error(`HTTP ${response.status}`);
    return response.json();
}

function applyType(node, data, keepTemplate = false) {
    const typeWidget = widget(node, "text_type");
    const templateWidget = widget(node, "template");
    const previewWidget = widget(node, "template_preview");
    const typeInfo = data.types?.[typeWidget?.value] || { templates: {}, categories: {} };
    const templateNames = Object.keys(typeInfo.templates || {});
    setOptions(templateWidget, ["None", ...templateNames]);
    // 即使自动提供了“默认模板”，切换类型后也始终从 None 开始，
    // 仅在用户手动选择“默认模板”时才将分类变量写入预览。
    if (!keepTemplate) setValue(templateWidget, "None", node);
    // 切换类型必须清空；载入已有工作流时则恢复所选模板的预览。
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
    for (let index = 1; index <= 20; index++) {
        const input = widget(node, `value_${index}`);
        if (!input) continue;
        const category = names[index - 1];
        input.label = category || `名称${index}`;
        input.hidden = !category;
        const choices = category ? Object.keys(typeInfo.categories?.[category] || {}) : [];
        setOptions(input, ["None", ...choices]);
        if (!category) setValue(input, "None", node);
    }
    node.setSize([node.size[0], node.computeSize()[1]]);
    node.setDirtyCanvas(true, true);
}

app.registerExtension({
    name: "apt.text_roles_template",
    async beforeRegisterNodeDef(nodeType, nodeData) {
        if (nodeData.name !== NODE_NAME) return;
        const originalCreated = nodeType.prototype.onNodeCreated;
        nodeType.prototype.onNodeCreated = function () {
            const result = originalCreated?.apply(this, arguments);
            this.__textRolesState = { data: { types: {} }, syncing: false };
            readData().then((data) => {
                this.__textRolesState.data = data;
                const typeInput = widget(this, "text_type");
                setOptions(typeInput, Object.keys(data.types || {}).length ? Object.keys(data.types) : ["None"]);
                applyType(this, data, true);
            }).catch((error) => console.warn("[text_roles_template] 无法加载 CSV 数据", error));

            const typeInput = widget(this, "text_type");
            const templateInput = widget(this, "template");
            const previewInput = widget(this, "template_preview");
            if (previewInput?.computeLayoutSize) {
                const computeLayoutSize = previewInput.computeLayoutSize.bind(previewInput);
                previewInput.computeLayoutSize = () => {
                    const size = computeLayoutSize();
                    return { ...size, minHeight: size.minHeight * 2 };
                };
            } else if (previewInput) {
                const computeSize = previewInput.computeSize?.bind(previewInput);
                previewInput.computeSize = (width) => {
                    const size = computeSize?.(width) || [width, 100];
                    return [size[0], size[1] * 2];
                };
            }
            const typeCallback = typeInput?.callback;
            if (typeInput) typeInput.callback = (value, ...args) => {
                typeCallback?.(value, ...args);
                applyType(this, this.__textRolesState.data);
            };
            const templateCallback = templateInput?.callback;
            if (templateInput) templateInput.callback = (value, ...args) => {
                templateCallback?.(value, ...args);
                const info = this.__textRolesState.data.types?.[widget(this, "text_type")?.value] || { templates: {}, categories: {} };
                setValue(previewInput, value === "None" ? "" : (info.templates?.[value] || ""), this);
                applyVariables(this, info);
            };
            const previewCallback = previewInput?.callback;
            if (previewInput) previewInput.callback = (value, ...args) => {
                previewCallback?.(value, ...args);
                const info = this.__textRolesState.data.types?.[widget(this, "text_type")?.value] || { categories: {} };
                applyVariables(this, info);
            };
            return result;
        };
    },
});
