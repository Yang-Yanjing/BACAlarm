# -*- coding: utf-8 -*-
import json
import os
from datetime import datetime

def generate_api_documentation():
    """
    生成API端点文档，将JSON格式的API数据转换为结构化的Word文档
    """
    
    # 读取API文档数据
    json_file = "enhanced_api_docs.json"
    if not os.path.exists(json_file):
        print(f"错误: 找不到文件 {json_file}")
        return
    
    try:
        with open(json_file, 'r', encoding='utf-8') as f:
            api_data = json.load(f)
    except Exception as e:
        print(f"错误: 无法读取JSON文件: {e}")
        return
    
    # 生成Markdown格式的文档
    doc_content = generate_markdown_doc(api_data)
    
    # 保存为Markdown文件
    output_file = "API端点文档.md"
    try:
        with open(output_file, 'w', encoding='utf-8') as f:
            f.write(doc_content)
        print(f"API文档已生成: {output_file}")
        
        # 尝试安装并使用python-docx生成Word文档
        try:
            generate_word_doc(api_data)
        except ImportError:
            print("提示: 如需生成Word文档，请安装python-docx库: pip install python-docx")
        
    except Exception as e:
        print(f"错误: 无法保存文档: {e}")


def generate_markdown_doc(api_data):
    """生成Markdown格式的API文档"""
    
    content = []
    content.append("# API资产发现文档\n")
    content.append(f"**生成时间:** {datetime.now().strftime('%Y年%m月%d日 %H:%M:%S')}\n")
    content.append("**说明:** 本文档通过网络流量分析自动生成，包含发现的所有API端点信息\n")
    content.append("---\n")
    
    # 统计信息
    total_hosts = len(api_data)
    total_apis = sum(len(host_data['api_groups']) for host_data in api_data)
    
    content.append("## 📊 统计概览\n")
    content.append(f"- **发现主机数量:** {total_hosts}\n")
    content.append(f"- **发现API组数量:** {total_apis}\n")
    content.append("- **聚类方法:** Drain3 + DAEGC深度聚类\n")
    content.append("- **质量评估:** 包含相似度、一致性和置信度分析\n\n")
    
    # 按主机组织API文档
    for host_idx, host_data in enumerate(api_data, 1):
        host = host_data['host']
        api_groups = host_data['api_groups']
        
        content.append(f"## 🖥️ 主机 {host_idx}: {host}\n")
        content.append(f"**API组数量:** {len(api_groups)}\n\n")
        
        # 按质量分数排序API组
        sorted_groups = sorted(
            api_groups, 
            key=lambda x: x['quality_metrics']['overall_quality'], 
            reverse=True
        )
        
        for group_idx, group in enumerate(sorted_groups, 1):
            content.append(f"### 📁 API组 {group_idx}: {group['primary_path']}\n")
            
            # 基本信息
            metrics = group['quality_metrics']
            content.append("**基本信息:**\n")
            content.append(f"- **主要路径:** `{group['primary_path']}`\n")
            content.append(f"- **聚类方法:** {group['cluster_type']}\n")
            content.append(f"- **请求数量:** {group['example_count']}\n")
            content.append(f"- **相似路径数:** {len(group['similar_paths'])}\n")
            
            # 质量指标
            content.append("\n**质量指标:**\n")
            content.append(f"- **整体质量分数:** {metrics['overall_quality']:.3f}\n")
            content.append(f"- **相似度分数:** {metrics['similarity_score']:.3f}\n")
            content.append(f"- **方法一致性:** {metrics['method_consistency']:.3f}\n")
            content.append(f"- **参数一致性:** {metrics['parameter_consistency']:.3f}\n")
            
            # HTTP方法详情
            content.append("\n**支持的HTTP方法:**\n")
            for method, method_data in group['methods'].items():
                content.append(f"\n#### {method} 方法\n")
                
                # 参数信息
                if method_data['parameters']:
                    content.append("**查询参数:**\n")
                    content.append("| 参数名 | 出现频率 | 是否必需 | 示例值 |\n")
                    content.append("|--------|----------|----------|--------|\n")
                    
                    for param, param_info in method_data['parameters'].items():
                        required = "是" if param_info['required'] else "否"
                        examples = ", ".join(str(ex) for ex in param_info['examples'][:3])
                        content.append(f"| {param} | {param_info['frequency']:.2f} | {required} | {examples} |\n")
                else:
                    content.append("**查询参数:** 无\n")
                
                # 请求体信息
                request_body = method_data['request_body']
                if request_body['has_body']:
                    content.append(f"\n**请求体类型:** {request_body['content_type']}\n")
                    if 'fields' in request_body and request_body['fields']:
                        content.append("**请求体字段:**\n")
                        content.append("| 字段名 | 出现频率 | 是否必需 |\n")
                        content.append("|--------|----------|----------|\n")
                        
                        for field, field_info in request_body['fields'].items():
                            required = "是" if field_info['required'] else "否"
                            content.append(f"| {field} | {field_info['frequency']:.2f} | {required} |\n")
                else:
                    content.append("**请求体:** 无\n")
                
                # 示例请求
                if method_data['examples']:
                    content.append("\n**示例请求:**\n")
                    for ex_idx, example in enumerate(method_data['examples'][:3], 1):
                        content.append(f"\n**示例 {ex_idx}:**\n")
                        content.append(f"- **路径:** `{example['path']}`\n")
                        content.append(f"- **置信度:** {example['confidence']}\n")
                        content.append(f"- **相似度:** {example['similarity']:.3f}\n")
                        if example['parameters']:
                            params_str = ", ".join([f"{k}={v}" for k, v in example['parameters'].items()])
                            content.append(f"- **参数:** {params_str}\n")
            
            # 相似路径列表
            if len(group['similar_paths']) > 1:
                content.append("\n**所有相似路径:**\n")
                for path in group['similar_paths']:
                    content.append(f"- `{path}`\n")
            
            content.append("\n---\n")
    
    # 附录
    content.append("## 📋 附录\n")
    content.append("### 术语说明\n")
    content.append("- **Drain3:** 日志模板挖掘算法，用于提取URL模式\n")
    content.append("- **DAEGC:** 深度自编码图聚类算法，用于细粒度API分组\n")
    content.append("- **质量分数:** 综合考虑相似度、一致性等因素的API组质量评估\n")
    content.append("- **置信度:** API分类的可信程度，分为高、中、低三个等级\n\n")
    
    content.append("### 聚类方法说明\n")
    content.append("- **DAEGC:** 使用深度学习进行的高质量聚类\n")
    content.append("- **KMeans:** DAEGC失败时的备选聚类方法\n")
    content.append("- **Fallback:** 所有聚类方法都失败时的兜底方案\n")
    
    return "\n".join(content)


def generate_word_doc(api_data):
    """生成Word格式的API文档"""
    try:
        from docx import Document
        from docx.shared import Inches
        from docx.enum.text import WD_ALIGN_PARAGRAPH
        from docx.oxml.shared import OxmlElement, qn
    except ImportError:
        raise ImportError("需要安装python-docx库")
    
    # 创建Word文档
    doc = Document()
    
    # 添加标题
    title = doc.add_heading('API资产发现文档', 0)
    title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    
    # 添加基本信息
    doc.add_heading('文档信息', level=1)
    info_para = doc.add_paragraph()
    info_para.add_run('生成时间: ').bold = True
    info_para.add_run(datetime.now().strftime('%Y年%m月%d日 %H:%M:%S'))
    info_para = doc.add_paragraph()
    info_para.add_run('说明: ').bold = True
    info_para.add_run('本文档通过网络流量分析自动生成，包含发现的所有API端点信息')
    
    # 统计信息
    doc.add_heading('统计概览', level=1)
    total_hosts = len(api_data)
    total_apis = sum(len(host_data['api_groups']) for host_data in api_data)
    
    stats_table = doc.add_table(rows=4, cols=2)
    stats_table.style = 'Table Grid'
    
    stats_data = [
        ('发现主机数量', str(total_hosts)),
        ('发现API组数量', str(total_apis)),
        ('聚类方法', 'Drain3 + DAEGC深度聚类'),
        ('质量评估', '包含相似度、一致性和置信度分析')
    ]
    
    for i, (key, value) in enumerate(stats_data):
        stats_table.cell(i, 0).text = key
        stats_table.cell(i, 1).text = value
    
    # 按主机组织API文档
    for host_idx, host_data in enumerate(api_data, 1):
        host = host_data['host']
        api_groups = host_data['api_groups']
        
        doc.add_heading(f'主机 {host_idx}: {host}', level=1)
        doc.add_paragraph(f'API组数量: {len(api_groups)}')
        
        # 按质量分数排序API组
        sorted_groups = sorted(
            api_groups, 
            key=lambda x: x['quality_metrics']['overall_quality'], 
            reverse=True
        )
        
        for group_idx, group in enumerate(sorted_groups, 1):
            doc.add_heading(f'API组 {group_idx}: {group["primary_path"]}', level=2)
            
            # 基本信息表
            info_table = doc.add_table(rows=5, cols=2)
            info_table.style = 'Table Grid'
            
            metrics = group['quality_metrics']
            info_data = [
                ('主要路径', group['primary_path']),
                ('聚类方法', group['cluster_type']),
                ('请求数量', str(group['example_count'])),
                ('相似路径数', str(len(group['similar_paths']))),
                ('整体质量分数', f"{metrics['overall_quality']:.3f}")
            ]
            
            for i, (key, value) in enumerate(info_data):
                info_table.cell(i, 0).text = key
                info_table.cell(i, 1).text = value
            
            # HTTP方法详情
            for method, method_data in group['methods'].items():
                doc.add_heading(f'{method} 方法', level=3)
                
                # 参数表
                if method_data['parameters']:
                    doc.add_paragraph('查询参数:')
                    param_table = doc.add_table(rows=len(method_data['parameters'])+1, cols=4)
                    param_table.style = 'Table Grid'
                    
                    # 表头
                    headers = ['参数名', '出现频率', '是否必需', '示例值']
                    for i, header in enumerate(headers):
                        param_table.cell(0, i).text = header
                    
                    # 参数数据
                    for row_idx, (param, param_info) in enumerate(method_data['parameters'].items(), 1):
                        param_table.cell(row_idx, 0).text = param
                        param_table.cell(row_idx, 1).text = f"{param_info['frequency']:.2f}"
                        param_table.cell(row_idx, 2).text = "是" if param_info['required'] else "否"
                        param_table.cell(row_idx, 3).text = ", ".join(str(ex) for ex in param_info['examples'][:3])
                else:
                    doc.add_paragraph('查询参数: 无')
                
                # 请求体信息
                request_body = method_data['request_body']
                if request_body['has_body']:
                    doc.add_paragraph(f'请求体类型: {request_body["content_type"]}')
                else:
                    doc.add_paragraph('请求体: 无')
    
    # 保存Word文档
    word_file = "API端点文档.docx"
    doc.save(word_file)
    print(f"Word文档已生成: {word_file}")


if __name__ == "__main__":
    generate_api_documentation()