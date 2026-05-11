import os
from docx import Document
from docx.oxml.ns import qn
from docx.shared import Pt

def insert_row_after(table, row_index):
    new_row = table.add_row()
    new_row_elm = new_row._tr
    target_row_elm = table.rows[row_index]._tr
    target_row_elm.addnext(new_row_elm)
    return new_row

def fill_existing_doc(data_list, input_path, output_path, info_dict):
    if not os.path.exists(input_path):
        raise FileNotFoundError(f"找不到模板文件: {input_path}")
        
    doc = Document(input_path)
    
    # 1. 填写顶部信息（你这部分已经成功了）
    for para in doc.paragraphs:
        if "枢纽名称：" in para.text:
            para.text = f"枢纽名称：{info_dict.get('hub_name', '')}    填报单位（盖章）：{info_dict.get('company', '')}"
        if "填表人及电话：" in para.text:
            para.text = f"填表人及电话：{info_dict.get('contact', '')}"

    table = doc.tables[0] 

    # --- 关键改进点：更加灵活的锚点搜索 ---
    def get_anchor_index(cat_str):
        for i, row in enumerate(table.rows):
            # 获取第一列的文本并去除所有空格
            cell_text = row.cells[0].text.replace(" ", "")
            # 检查是否包含类似 (一) 或 （一）
            possible_markers = [f"({cat_str})", f"（{cat_str}）"]
            for m in possible_markers:
                if m in cell_text:
                    return i
        return -1

    # 3. 分类插入逻辑
    for cat_label in ["一", "二", "三"]:
        # 过滤数据
        cat_data = [d for d in data_list if str(d.get("category")) == cat_label]
        
        # 调试信息：看看 Agent 到底抽到了多少个这个分类的项目
        print(f"DEBUG: 分类({cat_label}) 匹配到项目数: {len(cat_data)}")
        
        anchor_idx = get_anchor_index(cat_label)
        
        if anchor_idx != -1:
            print(f"DEBUG: 成功在表格第 {anchor_idx} 行找到分类({cat_label})的起始位置")
            # 反转列表以保证插入后顺序正确
            cat_data.reverse() 
            for idx, item in enumerate(cat_data):
                new_row = insert_row_after(table, anchor_idx)
                cells = new_row.cells
                
                # 填充内容
                cells[0].text = str(len(cat_data) - idx)
                cells[1].text = str(item.get('name', ''))
                cells[2].text = str(item.get('entity', ''))
                cells[3].text = str(item.get('content', ''))
                cells[4].text = str(item.get('year', ''))
                cells[5].text = str(item.get('total_invest', ''))
                cells[6].text = str(item.get('source', '企业自筹'))
                cells[7].text = str(item.get('status', ''))
                cells[8].text = str(item.get('completed_acc', ''))
                cells[9].text = "0.00"
                cells[10].text = str(item.get('remark', ''))
        else:
            print(f"⚠️ 警告：在 Word 模板中没找到分类({cat_label})的标题行，请检查模板格式！")

    # 4. 统一字体
    for row in table.rows:
        for cell in row.cells:
            for paragraph in cell.paragraphs:
                for run in paragraph.runs:
                    run.font.name = 'SimSun'
                    run._element.rPr.rFonts.set(qn('w:eastAsia'), 'SimSun')
                    run.font.size = Pt(9) # 适当调小字号防止撑破表格

    doc.save(output_path)