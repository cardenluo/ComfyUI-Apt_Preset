"""CSV 驱动的文本模板节点。

CSV 使用组词页面的列：标题、类型、分类、内容、变量。模板分类名称可为“模板”或“模版”，
模板里的 ``{分类}`` 会由同类型、同分类的条目内容替换。
类型分为通用类型（无模板，选中的分类内容直接追加到文本框）和专用类型（有模板，按模板替换）。
"""

import csv
import os
import random
import re

try:
    from aiohttp import web
    from server import PromptServer
except ImportError:  # 允许在 ComfyUI 之外导入、测试本模块。
    web = None
    PromptServer = None


class text_Prompt_library:
    """根据 text_roles.csv 的类型、模板和分类变量生成提示词。"""

    BASE_DIR = os.path.dirname(os.path.abspath(__file__))
    # 数据与节点代码放在同一目录。移动整个 ComfyUI-Apt_Preset 插件后仍可直接使用。
    CSV_PATH = os.path.join(BASE_DIR, "text_roles.csv")
    MAX_VARIABLES = 20
    TEMPLATE_CATEGORIES = {"模板", "模版"}

    @classmethod
    def csv_path(cls):
        return cls.CSV_PATH

    @classmethod
    def load_data(cls):
        """返回 {类型: {分类: {标题: 内容}}}，忽略不完整的 CSV 行。"""
        path = cls.csv_path()
        if not os.path.isfile(path):
            return {}
        try:
            with open(path, "r", encoding="utf-8-sig", newline="") as file:
                reader = csv.DictReader(file)
                result = {}
                for row in reader:
                    # 同时接受组词导出的中英文表头，方便直接共用数据库文件。
                    title = str(row.get("标题") or row.get("title") or "").strip()
                    item_type = str(row.get("类型") or row.get("type") or "").strip()
                    category = str(row.get("分类") or row.get("category") or "").strip()
                    content = str(row.get("内容") or row.get("content") or "").strip()
                    if not (title and item_type and category):
                        continue
                    result.setdefault(item_type, {}).setdefault(category, {})[title] = content
                return result
        except (OSError, csv.Error) as exc:
            print(f"[text_roles_template] 读取 CSV 失败: {exc}")
            return {}

    @classmethod
    def is_template_category(cls, category_name):
        """兼容“模板”“模版”以及组词库中的“编剧模板”等分类名。"""
        name = str(category_name or "").strip()
        return name in cls.TEMPLATE_CATEGORIES or "模板" in name or "模版" in name

    @classmethod
    def has_template(cls, categories):
        return any(cls.is_template_category(name) for name in (categories or {}))

    @classmethod
    def split_types(cls, data=None):
        """按是否自带模板分类拆分为通用类型与专用类型。"""
        data = cls.load_data() if data is None else (data or {})
        general, special = [], []
        for type_name, categories in data.items():
            (special if cls.has_template(categories) else general).append(type_name)
        return general, special

    @classmethod
    def templates_for(cls, categories):
        """合并模板分类；没有模板时自动生成一个由所有分类组成的默认模板。"""
        templates = {}
        for category_name, items in (categories or {}).items():
            if cls.is_template_category(category_name):
                templates.update(items)
        if not templates:
            variable_names = [
                str(category_name).strip()
                for category_name in (categories or {})
                if str(category_name).strip() and not cls.is_template_category(category_name)
            ]
            templates["默认模板"] = ",".join(f"{{{name}}}" for name in variable_names)
        return templates

    @classmethod
    def ui_data(cls):
        """前端所需的轻量数据；每次请求都重读 CSV，编辑数据后刷新浏览器即可。"""
        data = cls.load_data()
        general_types, special_types = cls.split_types(data)
        types = {}
        for type_name, categories in data.items():
            templates = cls.templates_for(categories)
            types[type_name] = {
                "templates": templates,
                "categories": categories,
            }
        return {
            "types": types,
            "general_types": general_types,
            "special_types": special_types,
            "max_variables": cls.MAX_VARIABLES,
        }

    @classmethod
    def INPUT_TYPES(cls):
        data = cls.load_data()
        general_types, special_types = cls.split_types(data)
        # JS 会在选择类型后缩小菜单范围。这里仍保留全量候选，确保 ComfyUI
        # 后端校验来自动态菜单的值时不会判定为非法枚举值。
        template_names = []
        value_names = []
        for type_name in special_types:
            for title in cls.templates_for(data[type_name]):
                if title not in template_names:
                    template_names.append(title)
        for categories in data.values():
            for items in categories.values():
                for title in items:
                    if title not in value_names:
                        value_names.append(title)
        # 按界面分组顺序排列：通用类型 -> 通用文本框 -> 通用分类下拉 -> 专用类型 -> 模板 -> 模板变量下拉。
        required = {
            "general_type": (["None", *general_types], {"label": "通用类型"}),
            "general_text": ("STRING", {
                "default": "", "multiline": True,
                "label": "通用提示词",
                "placeholder": "选择下方分类直接追加，每行一条；也可手动编辑",
            }),
            **{
                f"general_value_{index}": (["None", *value_names], {"label": f"通用分类{index}"})
                for index in range(1, cls.MAX_VARIABLES + 1)
            },
            "special_type": (["None", *special_types], {"label": "专用类型"}),
            "template": (["None", *template_names], {"label": "模板"}),
            "template_preview": ("STRING", {
                "default": "", "multiline": True,
                "label": "模板预览（可编辑）",
                "placeholder": "选择模板后自动填入；手动删除 {变量} 即成为固定文本",
            }),
            **{
                f"value_{index}": (["None", *value_names], {"label": f"专属变量{index}"})
                for index in range(1, cls.MAX_VARIABLES + 1)
            },
        }
        return {"required": required}

    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("提示词",)
    FUNCTION = "generate"
    CATEGORY = "Apt_Preset/prompt"
    DESCRIPTION = "通用类型选中分类后按行追加到文本框；专用类型按模板替换 {分类名}，None 随机填充；两者按行合并输出。"

    @classmethod
    def VALIDATE_INPUTS(cls, **_kwargs):
        """类型下拉仅用于前端填充，回选 None 时仍应允许执行。"""
        return True

    @classmethod
    def IS_CHANGED(cls, **_kwargs):
        """禁用 ComfyUI 缓存，使值为 None 的分类在每次排队时重新随机。"""
        return float("nan")

    @staticmethod
    def _variables(template_text):
        names = []
        for match in re.finditer(r"\{([^{}]+)\}", str(template_text or "")):
            name = match.group(1).strip()
            if name and name not in names:
                names.append(name)
        return names

    def generate(self, general_type, general_text, special_type, template, template_preview="", **kwargs):
        data = self.load_data()
        categories = data.get(str(special_type), {})
        templates = self.templates_for(categories)
        # 有预览时它就是用户当前模板；用户删除某个 {变量} 后，该处自然保留为固定文本。
        source = str(template_preview or "")
        if not source:
            source = str(templates.get(str(template), ""))

        result = source
        for index, category_name in enumerate(self._variables(source), start=1):
            if index > self.MAX_VARIABLES:
                break
            choices = categories.get(category_name, {})
            # CSV 中没有该分类时保留占位符，避免未知变量被静默清空。
            if not choices:
                continue
            selected = str(kwargs.get(f"value_{index}", "None") or "None")
            if selected == "None":
                value = random.choice(list(choices.values()))
            else:
                value = str(choices.get(selected, ""))
            result = result.replace("{" + category_name + "}", value)

        # 通用输出只取文本框内容；general_type 仅用于前端选择填充，回选 None 不影响已填内容。
        general_part = str(general_text or "").strip()
        special_part = result.strip()
        return ("\n".join(part for part in (general_part, special_part) if part),)


if PromptServer is not None and web is not None:
    @PromptServer.instance.routes.get("/apt_preset/text_roles_template/data")
    async def text_roles_template_data(_request):
        return web.json_response(text_Prompt_library.ui_data())
