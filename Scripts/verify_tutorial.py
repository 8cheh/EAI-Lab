# -*- coding: utf-8 -*-
"""校验生成的教程 DOCX 内容。"""
from pathlib import Path
from docx import Document

path = str(Path(__file__).resolve().parent.parent / "软件" / "EAI-Lab-Setup-v1.1" / "教程.docx")
doc = Document(path)
paras = [p.text for p in doc.paragraphs]
print("段落数:", len(paras))
print("表格数:", len(doc.tables))
images = [r for r in doc.part.rels.values() if "image" in r.reltype]
print("图片数:", len(images))
print("--- 前 25 段 ---")
for t in paras[:25]:
    if t.strip():
        print(t)
print("--- 标题检查 ---")
for key in ["一、软件包里有什么", "二、安装步骤", "三、启动与运行", "四、认识界面",
            "五、快速上手", "六、常用快捷键", "七、卸载", "八、常见问题"]:
    found = any(key in t for t in paras)
    print(f"  {key}: {'OK' if found else '缺失'}")
