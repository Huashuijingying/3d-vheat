# 风格参考（12 张用户样图）与设计语言

本目录 12 张 jpeg 为**绘图风格唯一基准**（来源：用户提供）。
色值由程序化取色自样图（见各图 salient 色），版式语法取自统计图样张（Elastic-Net 双面板图）。

## 设计语言（复刻要点）
1. **色系（莫兰迪低饱和）**：奶油 #F6E0C1/#F7EDD9；雾蓝 #9DB6C0/#C6D2DA；
   主蓝 #2F5AA8（主线/强调，节制使用）；灰绿 #8FAE8B/#7C8E70；陶土 #C98F7E/#E7BDAD；
   沙金 #D9BE8A；藕紫 #A79BB5；暖灰 #3F3D3A（文字/轴线）
2. **版式**：bold 面板标题 "A. Title"；注释用白底圆角细框；阈值/参考用虚线 + 箭头注释；
   误差棒 + 淡色置信带；图例=底部横排、无框；细点阵横向网格；四边细框内向刻度
3. **字体**：无衬线（Helvetica/Arial），数学 STIX-sans；字号层级 7.5/8/8.5/9
4. **禁止**：图内标题重复正文、大面积高饱和填充、图例压线、网格压数据

## 落地
- 统一实现：`experiments/report/style.py`（`apply_style/panel_title/annot_box/ref_line/_legend_row`）
- 已按此风格重绘：`paper/figures/fig_d1_bounds.*`、`fig_d2_mechanism.*`
- 后续所有图必须走 `style.py`，禁止单独硬编码颜色
