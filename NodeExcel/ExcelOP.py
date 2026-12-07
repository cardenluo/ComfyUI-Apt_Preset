import os, re
from typing import Dict, List, Tuple

from PIL import Image as PILImage
from io import BytesIO
import csv





from ..main_unit import *


#------------------------------------------------------------
# 安全导入检查 -- 将导入语句修改为以下形式

try:
    import openpyxl
except ImportError:
    openpyxl = None
    print("Warning: openpyxl not installed, Excel-related nodes will not be available")

try:
    from openpyxl.drawing.image import Image as OpenpyxlImage
except ImportError:
    OpenpyxlImage = None
    print("Warning: openpyxl.drawing.image not available")

try:
    from openpyxl.utils import get_column_letter
except ImportError:
    get_column_letter = None
    print("Warning: openpyxl.utils.get_column_letter not available")


#------------------------------------------------------------


class excel_search_data:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "excel_path": ("STRING", {"default": "excel_file_path.xlsx"}),
                "sheet_name": ("STRING", {"default": "Sheet1"}),
                "search_content": ("STRING", {"default": ""}),
                "search_mode": (["Precise_search", "Fuzzy_search"], {"default": "Precise_search"}),
            },
            "optional": {   } 
        }

    RETURN_TYPES = ("STRING", "INT", "INT")
    RETURN_NAMES = ("debug", "row", "col")
    FUNCTION = "search_data"
    CATEGORY = "Apt_Preset/prompt/excel"

    def IS_CHANGED(): return float("NaN")

    def search_data(self, excel_path, sheet_name, search_content, search_mode):
        try:
            if not os.path.exists(excel_path):
                return (f"Error: File does not exist at path: {excel_path}", None, None)
            if not os.access(excel_path, os.R_OK):
                return (f"Error: No read permission for file at path: {excel_path}", None, None)
            workbook = openpyxl.load_workbook(excel_path, read_only=True, data_only=True)
            sheet = workbook[sheet_name]

            results = []
            found_row = None
            found_col = None
            for row in range(1, sheet.max_row + 1):
                for col in range(1, sheet.max_column + 1):
                    cell = sheet.cell(row=row, column=col)
                    cell_value = cell.value if cell.value is not None else ""
                    cell_value_str = str(cell_value)
                    if (search_mode == "Precise_search" and cell_value_str == search_content) or \
                        (search_mode == "Fuzzy_search" and search_content in cell_value_str):
                        results.append(f"{sheet_name}|{row}|{col}|{cell_value}")
                        found_row = row
                        found_col = col

            workbook.close()
            del workbook
            if not results:
                return ("No results found.", None, None)
            return ("\n".join(results), found_row, found_col)
        except Exception as e:
            return (f"Error: {str(e)}", None, None)


class excel_row_diff:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "excel_path": ("STRING", {"default": "excel_file_path.xlsx"}),
                "sheet_name": ("STRING", {"default": "Sheet1"}),
                "col_data": ("INT", {"default": 1, "min": 1, "step": 1}),
                "col_finish": ("INT", {"default": 1, "min": 1, "step": 1}),
            },
            "optional": {} 
        }

    RETURN_TYPES = ("INT", "INT", "INT")
    RETURN_NAMES = ("count", "count_data", "count_finish")
    FUNCTION = "excel_row_diff"
    CATEGORY = "Apt_Preset/prompt/excel"
    DESCRIPTION = """
    - col_data=2: 统计第2列,从上到下连续非空单元格总数count1
    - col_finish=3: 统计第3列,从上到下连续非空单元格总数count2
    - 输出未对齐的数量:count_data-count_finish
    """

    def IS_CHANGED(cls): 
        return float("NaN")

    def excel_row_diff(self, excel_path, sheet_name, col_data, col_finish):
        try:
            if not os.path.exists(excel_path):
                raise Exception(f"Error: File does not exist at path: {excel_path}")

            if not os.access(excel_path, os.R_OK):
                raise Exception(f"Error: No read permission for file at path: {excel_path}")

            workbook = openpyxl.load_workbook(excel_path, read_only=True, data_only=True)
            sheet = workbook[sheet_name]

            def count_cells(col_index):
                if col_index == 0:  # 跳过无效列
                    return 0
                count = 0
                for row in range(1, sheet.max_row + 1):
                    cell_value = sheet.cell(row=row, column=col_index).value
                    if cell_value is not None:
                        count += 1
                    else:
                        break
                return count

            count1 = count_cells(col_data)
            count2 = count_cells(col_finish)

            result = abs(count1 - count2)

            workbook.close()
            del workbook

            return (result, count1, count2)

        except Exception as e:
            raise Exception(f"Error: {str(e)}")


class excel_column_diff:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "excel_path": ("STRING", {"default": "excel_file_path.xlsx"}),
                "sheet_name": ("STRING", {"default": "Sheet1"}),
                "row_data": ("INT", {"default": 1, "min": 1, "step": 1}),
                "row_finish": ("INT", {"default": 1, "min": 1, "step": 1}),
            },
            "optional": {}
        }

    RETURN_TYPES = ("INT", "INT", "INT")
    RETURN_NAMES = ("count", "count_data", "count_finish")
    FUNCTION = "excel_column_diff"
    CATEGORY = "Apt_Preset/prompt/excel"
    DESCRIPTION = """
    - row_data=2: 统计第2行,从左到右连续非空单元格总数count1
    - row_finish=3: 统计第3行,从左到右连续非空单元格总数count2
    - 输出未对齐的数量:count_data-count_finish
    """

    def IS_CHANGED(cls):
        return float("NaN")

    def excel_column_diff(self, excel_path, sheet_name, row_data, row_finish):
        try:
            if not os.path.exists(excel_path):
                raise Exception(f"Error: File does not exist at path: {excel_path}")

            if not os.access(excel_path, os.R_OK):
                raise Exception(f"Error: No read permission for file at path: {excel_path}")

            workbook = openpyxl.load_workbook(excel_path, read_only=True, data_only=True)
            sheet = workbook[sheet_name]

            def count_cells(row_index):
                if row_index == 0:  # 跳过无效行
                    return 0
                count = 0
                for col in range(1, sheet.max_column + 1):
                    cell_value = sheet.cell(row=row_index, column=col).value
                    if cell_value is not None:
                        count += 1
                    else:
                        break
                return count

            count1 = count_cells(row_data)
            count2 = count_cells(row_finish)

            result = abs(count1 - count2)

            workbook.close()
            del workbook

            return (result, count1, count2)

        except Exception as e:
            raise Exception(f"Error: {str(e)}")






#------------------------------------------------------------建设中------------------------




class excel_insert_image_easy:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "excel_path": ("STRING", {"default": "excel_file_path.xlsx"}),
                "sheet_name": ("STRING", {"default": "Sheet1"}),
                "row": ("INT", {"default": 1, "min": 1}),
                "column": ("INT", {"default": 1, "min": 1}),
                "img_height": ("INT", {"default": 256, "max": 2048, "min": 64}),
                "image": ("IMAGE",),
            },
            "optional": {
                "debug_output": ("BOOLEAN", {"default": False, "label_on": "启用", "label_off": "禁用"}),
            },
        }

    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("debug",)
    FUNCTION = "write_image"
    CATEGORY = "Apt_Preset/prompt/excel"
    OUTPUT_NODE = True  # 标记为输出节点

    @classmethod
    def IS_CHANGED(cls):
        return float("NaN")

    def write_image(self, excel_path, sheet_name, row, column, img_height, image, debug_output=False):
        try:
            target_row = max(1, row)
            target_col = max(1, column)

            if not os.path.exists(excel_path):
                error_msg = f"Error: Excel file does not exist at path: {excel_path}"
                if debug_output:
                    print(error_msg)
                return (error_msg,)
            if not os.access(excel_path, os.W_OK):
                error_msg = f"Error: No write permission for Excel file at path: {excel_path}"
                if debug_output:
                    print(error_msg)
                return (error_msg,)

            workbook = openpyxl.load_workbook(excel_path, read_only=False, data_only=True)
            sheet = workbook[sheet_name]

            cell_address = get_column_letter(target_col) + str(target_row)

            if hasattr(image, 'cpu'):
                image_np = image.cpu().numpy()
            else:
                image_np = image

            if len(image_np.shape) == 4:
                image_np = image_np[0]

            if image_np.max() <= 1.0:
                image_np = (image_np * 255).astype('uint8')
            else:
                image_np = image_np.astype('uint8')

            pil_img = PILImage.fromarray(image_np)

            width, height = pil_img.size
            scale = img_height / height
            target_width = int(width * scale)
            resized_img = pil_img.resize((target_width, img_height), PILImage.LANCZOS)

            img_byte_arr = BytesIO()
            resized_img.save(img_byte_arr, format='PNG')
            img_byte_arr.seek(0)
            openpyxl_img = OpenpyxlImage(img_byte_arr)

            column_letter = get_column_letter(target_col)
            
            sheet.column_dimensions[column_letter].width = target_width * 0.75 / 7
            
            sheet.row_dimensions[target_row].height = 192

            sheet.add_image(openpyxl_img, cell_address)

            workbook.save(excel_path)
            workbook.close()

            success_msg = "Image inserted and scaled successfully!"
            if debug_output:
                print(success_msg)
            return (success_msg,)

        except PermissionError as pe:
            error_msg = f"Permission Error: {str(pe)}"
            if debug_output:
                print(error_msg)
            return (error_msg,)
        except Exception as e:
            error_msg = f"Error: {str(e)}"
            if debug_output:
                print(error_msg)
            return (error_msg,)




class excel_read_easy:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "excel_path": ("STRING", {"default": "excel_file_path.xlsx"}),
                "sheet_name": ("STRING", {"default": "Sheet1"}),
                "row": ("INT", {"default": 1, "min": 1}),
                "column": ("INT", {"default": 1, "min": 1}),
            },
            "optional": {}
        }

    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("data",)
    FUNCTION = "excel_read"
    CATEGORY = "Apt_Preset/prompt/excel"

    @classmethod
    def IS_CHANGED(cls):
        return float("NaN")

    def excel_read(self, excel_path, sheet_name, row, column):
        try:
            target_row = max(1, row)
            target_col = max(1, column)

            if not os.path.exists(excel_path):
                return (f"Error: File does not exist at path: {excel_path}",)

            if not os.access(excel_path, os.R_OK):
                return (f"Error: No read permission for file at path: {excel_path}",)

            workbook = openpyxl.load_workbook(excel_path, read_only=True, data_only=True)
            sheet = workbook[sheet_name]

            cell_value = sheet.cell(row=target_row, column=target_col).value
            result = str(cell_value) if cell_value is not None else ""

            workbook.close()
            del workbook

            return (result,)

        except Exception as e:
            return (f"Error: {str(e)}",)



class excel_write_data_easy:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "excel_path": ("STRING", {"default": "excel_file_path.xlsx"}),
                "sheet_name": ("STRING", {"default": "Sheet1"}),
                "row": ("INT", {"default": 1, "min": 1}),
                "column": ("INT", {"default": 1, "min": 1}),
                "data": ("STRING", {"forceInput": True, }),
            },
            "optional": {
            }
        }
    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("debug",)
    FUNCTION = "write_data"
    CATEGORY = "Apt_Preset/prompt/excel"
    OUTPUT_NODE = True
    @classmethod
    def IS_CHANGED(cls):
        return float("NaN")
    def write_data(self, excel_path, sheet_name, row, column, data,):

        try:
            target_row = max(1, row)
            target_col = max(1, column)
            if not os.path.exists(excel_path):
                error_msg = f"Error: File does not exist at path: {excel_path}"

            if not os.access(excel_path, os.W_OK):
                error_msg = f"Error: No write permission for file at path: {excel_path}"

            workbook = openpyxl.load_workbook(excel_path)
            if sheet_name not in workbook.sheetnames:
                workbook.create_sheet(sheet_name)
            sheet = workbook[sheet_name]
            sheet.cell(row=target_row, column=target_col).value = None
            if data.strip():
                sheet.cell(row=target_row, column=target_col).value = data.strip()
                sheet.cell(row=target_row, column=target_col).alignment = openpyxl.styles.Alignment(wrap_text=True, vertical='top')

                success_msg = f"成功将数据整体写入行 {target_row} 列 {target_col}"
            else:
                success_msg = "未写入数据，输入内容为空"
            workbook.save(excel_path)
            workbook.close()

            return (success_msg,)
        except PermissionError as pe:
            error_msg = f"权限错误: {str(pe)}"

            return (error_msg,)
        except Exception as e:
            error_msg = f"错误: {str(e)}"
            return (error_msg,)
    



class excel_Prompter:  
    BASE_DIR = os.path.dirname(os.path.abspath(__file__))
    EXCEL_DIR = os.path.join(BASE_DIR, "global")
    CONFIG_FILE = os.path.join(EXCEL_DIR, "config.xlsx")
    excel_data: Dict[str, Dict] = {}
    excel_files: List[str] = []
    
    @classmethod
    def load_config(cls) -> List[str]:
        if not os.path.exists(cls.CONFIG_FILE):
            print(f"配置文件不存在: {cls.CONFIG_FILE}")
            return []
        try:
            workbook = openpyxl.load_workbook(cls.CONFIG_FILE, read_only=True, data_only=True)
            sheet = workbook.active
            xlsx_files = []
            row = 1
            while True:
                cell_value = sheet.cell(row=row, column=2).value
                if cell_value is None:
                    break
                file_name = str(cell_value).strip()
                if file_name and file_name.lower().endswith('.xlsx'):
                    xlsx_files.append(file_name)
                row += 1
            workbook.close()
            cls.excel_files = [os.path.splitext(f)[0] for f in xlsx_files]
            return xlsx_files
        except Exception as e:
            print(f"读取配置文件失败: {e}")
            return []
    
    @classmethod
    def load_all_excels(cls) -> None:
        xlsx_files = cls.load_config()
        cls.excel_data = {}
        for file in xlsx_files:
            key = os.path.splitext(file)[0]
            file_path = os.path.join(cls.EXCEL_DIR, file)
            cls.excel_data[key] = cls.load_excel(file_path)
    
    @staticmethod
    def load_excel(excel_path: str) -> dict:
        if not os.path.exists(excel_path):
            print(f"Excel文件不存在: {excel_path}")
            return {"文件不存在": ["", "", ""]}
        try:
            workbook = openpyxl.load_workbook(excel_path, read_only=True, data_only=True)
            sheet = workbook.active
            headers = next(sheet.iter_rows(values_only=True))
            id_col = headers.index('ID') if 'ID' in headers else 0
            pos_col = headers.index('Positive') if 'Positive' in headers else 1
            neg_col = headers.index('Negative') if 'Negative' in headers else 2
            help_col = headers.index('Help') if 'Help' in headers else 3
            data = {}
            for row in sheet.iter_rows(min_row=2, values_only=True):
                if row[id_col]:
                    pos_val = str(row[pos_col] or '') if len(row) > pos_col else ''
                    neg_val = str(row[neg_col] or '') if len(row) > neg_col else ''
                    help_val = str(row[help_col] or '') if len(row) > help_col else ''
                    data[row[id_col]] = [pos_val, neg_val, help_val]
            workbook.close()
            return data if data else {"无有效数据": ["", "", ""]}
        except Exception as e:
            print(f"加载Excel失败: {excel_path} - {e}")
            return {"加载失败": ["", "", ""]}
    
    @staticmethod
    def split_with_quotes(s):
        pattern = r'"([^"]*)"|\s*([^,]+)'
        matches = re.finditer(pattern, s)
        return [match.group(1) or match.group(2).strip() for match in matches if match.group(1) or match.group(2).strip()]
    
    def single_replace(self, text, target, replacement):
        if not target or not replacement:
            return text
        target_clean = target.strip('"').strip()
        replacement_clean = replacement.strip('"').strip()
        pattern = re.escape(target_clean)
        return re.sub(pattern, replacement_clean, text)
    
    def multi_replace(self, text, multi_targets, multi_replacements):
        if not multi_targets or not multi_replacements:
            return text
        targets = multi_targets.split('@')
        replacements = multi_replacements.split('@')
        min_len = min(len(targets), len(replacements))
        targets = targets[:min_len]
        replacements = replacements[:min_len]
        result = text
        for target, replacement in zip(targets, replacements):
            result = self.single_replace(result, target.strip(), replacement.strip())
        return result

    @classmethod
    def INPUT_TYPES(cls):
        cls.load_all_excels()
        input_config = {
            "required": {

            },
            "optional": {
                "language": ("BOOLEAN", {"default": True, "label_on": "英文", "label_off": "中文"}),
            }
        }
        for file_key in cls.excel_files:
            options = list(cls.excel_data[file_key].keys())
            options.insert(0, "None")
            input_config["required"][file_key] = (options,)
        return input_config
    
    RETURN_TYPES = ("STRING", )  
    RETURN_NAMES = ("pos", )  
    FUNCTION = "execute"
    CATEGORY = "Apt_Preset/prompt"

    def execute(self, language=True, **kwargs):
        excel_positives = []
        excel_negatives = []
        
        for file_key in self.excel_files:
            selected_value = kwargs.get(file_key)
            if selected_value == "None":
                continue
            if selected_value in self.excel_data[file_key]:
                excel_data = self.excel_data[file_key][selected_value]
                pos_parts = [part.strip() for part in self.split_with_quotes(excel_data[0]) if part.strip()]
                neg_parts = [part.strip() for part in self.split_with_quotes(excel_data[1]) if part.strip()]
                
                if pos_parts:
                    selected_pos = pos_parts[0]
                    excel_positives.append(selected_pos)
                if neg_parts:
                    selected_neg = neg_parts[0]
                    excel_negatives.append(selected_neg)
        
        positive_prompt = ", ".join(filter(None, excel_positives))
        negative_prompt = ", ".join(filter(None, excel_negatives))
        
        final_output = negative_prompt if language else positive_prompt
        
        if not final_output:
            final_output = "❌ No valid excel content"
        
        return (final_output, )











