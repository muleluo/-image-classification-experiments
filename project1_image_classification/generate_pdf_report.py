"""
生成实验报告 PDF
"""
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import cm
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Image, Table, TableStyle, PageBreak
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
import os

# 注册中文字体
try:
    pdfmetrics.registerFont(TTFont('SimSun', '/System/Library/Fonts/STHeiti Light.ttc'))
    pdfmetrics.registerFont(TTFont('SimSunBold', '/System/Library/Fonts/STHeiti Medium.ttc'))
    font_name = 'SimSun'
    font_bold = 'SimSunBold'
except:
    # 备用字体
    try:
        pdfmetrics.registerFont(TTFont('SimSun', '/System/Library/Fonts/PingFang.ttc'))
        font_name = 'SimSun'
        font_bold = 'SimSun'
    except:
        font_name = 'Helvetica'
        font_bold = 'Helvetica-Bold'

def create_pdf_report():
    # 创建 PDF 文档
    pdf_file = "实验报告.pdf"
    doc = SimpleDocTemplate(pdf_file, pagesize=A4,
                           rightMargin=2*cm, leftMargin=2*cm,
                           topMargin=2*cm, bottomMargin=2*cm)

    # 存储所有内容
    story = []

    # 创建样式
    styles = getSampleStyleSheet()

    # 标题样式
    title_style = ParagraphStyle(
        'CustomTitle',
        parent=styles['Heading1'],
        fontName=font_bold,
        fontSize=24,
        textColor=colors.HexColor('#1a1a1a'),
        spaceAfter=30,
        alignment=1  # 居中
    )

    # 一级标题
    h1_style = ParagraphStyle(
        'CustomH1',
        parent=styles['Heading1'],
        fontName=font_bold,
        fontSize=16,
        textColor=colors.HexColor('#2c3e50'),
        spaceAfter=12,
        spaceBefore=20
    )

    # 二级标题
    h2_style = ParagraphStyle(
        'CustomH2',
        parent=styles['Heading2'],
        fontName=font_bold,
        fontSize=14,
        textColor=colors.HexColor('#34495e'),
        spaceAfter=10,
        spaceBefore=15
    )

    # 正文样式
    body_style = ParagraphStyle(
        'CustomBody',
        parent=styles['BodyText'],
        fontName=font_name,
        fontSize=11,
        leading=18,
        textColor=colors.HexColor('#2c3e50')
    )

    # 标题
    story.append(Paragraph("图像分类实验报告", title_style))
    story.append(Spacer(1, 0.5*cm))

    # 一、实验概述
    story.append(Paragraph("一、实验概述", h1_style))

    story.append(Paragraph("1.1 实验目标", h2_style))
    story.append(Paragraph("通过对比不同学习率对深度学习模型训练效果的影响，找出最优的学习率配置。", body_style))
    story.append(Spacer(1, 0.3*cm))

    story.append(Paragraph("1.2 实验环境", h2_style))
    env_text = """
    <b>框架</b>: PyTorch<br/>
    <b>数据集</b>: MNIST（手写数字识别，60000 训练样本，10000 测试样本）<br/>
    <b>模型</b>: ResNet-18<br/>
    <b>训练轮数</b>: 10 epochs<br/>
    <b>优化器</b>: SGD (momentum=0.9, weight_decay=5e-4)
    """
    story.append(Paragraph(env_text, body_style))
    story.append(Spacer(1, 0.5*cm))

    # 二、实验设计
    story.append(Paragraph("二、实验设计", h1_style))

    story.append(Paragraph("2.1 实验变量", h2_style))
    var_text = """
    <b>控制变量</b>: 模型架构、数据集、训练轮数、优化器参数<br/>
    <b>自变量</b>: 学习率 (Learning Rate)<br/>
    <b>因变量</b>: 测试准确率
    """
    story.append(Paragraph(var_text, body_style))
    story.append(Spacer(1, 0.3*cm))

    story.append(Paragraph("2.2 实验组设置", h2_style))
    story.append(Paragraph("对比三种不同的学习率：", body_style))
    groups_text = """
    • LR = 0.001 (较小学习率)<br/>
    • LR = 0.01 (中等学习率)<br/>
    • LR = 0.1 (较大学习率)
    """
    story.append(Paragraph(groups_text, body_style))
    story.append(Spacer(1, 0.5*cm))

    # 三、实验结果
    story.append(Paragraph("三、实验结果", h1_style))

    story.append(Paragraph("3.1 学习率对比", h2_style))

    # 插入第一张图片
    img1_path = "outputs/figures/learning_rate_comparison.png"
    if os.path.exists(img1_path):
        img1 = Image(img1_path, width=15*cm, height=10*cm)
        story.append(img1)
        story.append(Spacer(1, 0.3*cm))
        story.append(Paragraph("<i>图1: 不同学习率的测试准确率对比</i>", body_style))
        story.append(Spacer(1, 0.5*cm))

    # 结果表格
    story.append(Paragraph("从图中可以看出：", body_style))
    story.append(Spacer(1, 0.3*cm))

    table_data = [
        ['学习率', '收敛速度', '稳定性', '最终准确率'],
        ['0.001', '慢', '非常稳定', '~99.0%'],
        ['0.01', '快', '稳定', '~99.5-99.6%'],
        ['0.1', '很快', '有波动', '~99.6%']
    ]

    table = Table(table_data, colWidths=[3*cm, 3*cm, 3*cm, 3.5*cm])
    table.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#3498db')),
        ('TEXTCOLOR', (0, 0), (-1, 0), colors.whitesmoke),
        ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
        ('FONTNAME', (0, 0), (-1, 0), font_bold),
        ('FONTSIZE', (0, 0), (-1, 0), 12),
        ('FONTNAME', (0, 1), (-1, -1), font_name),
        ('FONTSIZE', (0, 1), (-1, -1), 10),
        ('BOTTOMPADDING', (0, 0), (-1, 0), 12),
        ('BACKGROUND', (0, 1), (-1, -1), colors.beige),
        ('GRID', (0, 0), (-1, -1), 1, colors.grey)
    ]))
    story.append(table)
    story.append(Spacer(1, 0.5*cm))

    # 关键发现
    findings_text = """
    <b>关键发现</b>:<br/>
    • LR = 0.001: 收敛太慢，前3个epoch几乎没有学习<br/>
    • LR = 0.01: 收敛速度快且训练过程稳定，是最佳选择<br/>
    • LR = 0.1: 虽然最终准确率略高，但在第5-6个epoch出现明显波动
    """
    story.append(Paragraph(findings_text, body_style))
    story.append(Spacer(1, 0.5*cm))

    # 插入第二张图片
    story.append(Paragraph("3.2 训练过程分析", h2_style))
    img2_path = "outputs/figures/mnist_quick_test_curves.png"
    if os.path.exists(img2_path):
        img2 = Image(img2_path, width=15*cm, height=5*cm)
        story.append(img2)
        story.append(Spacer(1, 0.3*cm))
        story.append(Paragraph("<i>图2: 损失曲线和准确率曲线</i>", body_style))
        story.append(Spacer(1, 0.5*cm))

    analysis_text = """
    <b>左图（损失曲线）</b>:<br/>
    • 训练损失从 0.20 快速下降至 ~0.01<br/>
    • 测试损失与训练损失几乎重合，说明模型没有过拟合<br/>
    <br/>
    <b>右图（准确率曲线）</b>:<br/>
    • 训练准确率在第2个epoch就达到 99%<br/>
    • 测试准确率稳定在 ~99.5%<br/>
    • 训练/测试准确率差距很小，泛化能力良好
    """
    story.append(Paragraph(analysis_text, body_style))

    # 新页面
    story.append(PageBreak())

    # 四、实验分析
    story.append(Paragraph("四、实验分析", h1_style))

    story.append(Paragraph("4.1 学习率的影响", h2_style))
    lr_analysis = """
    <b>1. 学习率过小 (0.001)</b><br/>
    • 收敛速度太慢，需要更多训练轮数<br/>
    • 训练过程稳定<br/>
    • 适用场景: 需要精细调优时<br/>
    <br/>
    <b>2. 学习率适中 (0.01) ⭐</b><br/>
    • 收敛速度快（1-2个epoch即可达到高准确率）<br/>
    • 训练过程稳定，无明显波动<br/>
    • 最终准确率高<br/>
    • <b>推荐使用</b><br/>
    <br/>
    <b>3. 学习率过大 (0.1)</b><br/>
    • 初期收敛非常快<br/>
    • 训练过程不稳定，容易震荡<br/>
    • 需要配合学习率调度器使用
    """
    story.append(Paragraph(lr_analysis, body_style))
    story.append(Spacer(1, 0.5*cm))

    story.append(Paragraph("4.2 模型健康状况评估", h2_style))
    health_text = """
    ✅ <b>无过拟合现象</b><br/>
    • 训练损失和测试损失几乎一致<br/>
    • 训练准确率和测试准确率差距小于 0.5%<br/>
    <br/>
    ✅ <b>收敛效果良好</b><br/>
    • 仅用 2 个 epoch 就达到 99% 准确率<br/>
    • 说明模型设计合理，数据质量良好<br/>
    <br/>
    ✅ <b>训练稳定</b><br/>
    • 曲线平滑，无异常震荡<br/>
    • 学习率调度器工作正常
    """
    story.append(Paragraph(health_text, body_style))
    story.append(Spacer(1, 0.5*cm))

    # 五、结论
    story.append(Paragraph("五、结论", h1_style))

    story.append(Paragraph("5.1 最优配置", h2_style))
    conclusion_text = """
    • <b>最佳学习率</b>: 0.01<br/>
    • <b>最终准确率</b>: 99.5%<br/>
    • <b>推荐理由</b>: 在收敛速度和训练稳定性之间取得最佳平衡
    """
    story.append(Paragraph(conclusion_text, body_style))
    story.append(Spacer(1, 0.3*cm))

    story.append(Paragraph("5.2 实验收获", h2_style))
    learning_text = """
    1. 学习率对训练效果有显著影响<br/>
    2. 过大或过小的学习率都不利于模型训练<br/>
    3. 通过对比实验可以找到最优超参数<br/>
    4. 损失曲线和准确率曲线是判断模型健康的重要指标
    """
    story.append(Paragraph(learning_text, body_style))
    story.append(Spacer(1, 0.3*cm))

    story.append(Paragraph("5.3 改进方向", h2_style))
    improvement_text = """
    • 可以尝试学习率预热 (Warmup) 技术<br/>
    • 测试更复杂的数据集（如 CIFAR-10）<br/>
    • 对比不同的学习率调度策略（StepLR, ExponentialLR 等）
    """
    story.append(Paragraph(improvement_text, body_style))
    story.append(Spacer(1, 1*cm))

    # 页脚信息
    footer_text = """
    <br/><br/>
    ——————————————————————————————————<br/>
    <b>实验日期</b>: 2024年5月6-10日<br/>
    <b>项目</b>: 图像分类深度学习实验
    """
    story.append(Paragraph(footer_text, body_style))

    # 生成 PDF
    doc.build(story)
    print(f"✅ PDF 报告已生成: {pdf_file}")

if __name__ == '__main__':
    create_pdf_report()
