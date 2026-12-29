# 历史行业分类与信号可用日

历史选股按[中国上市公司协会公布的行业分类结果](https://www.capco.org.cn/#/services/articleList?parentId=147&categoryId=127&expanded=116)分组。取每期原表的行业大类，限定在 v6 已冻结的 2,150 只沪深股票内。v7 展示用的 2026 年 12 月 29 日申万一级分类未参与历史选股。

## 有效时点

以中上协官网列出的发布日期为准。公告仅标日期，系统从发布后的首个交易日盘后才采用新表。同一公告日的盘后信号仍用旧表。每期都全量替换，缺少对应分类的股票返回空字符串。行业编号在不同年份可能变化，按当期大类名称分组。

| 分类期 | 发布日期 | 首个可用信号日 | 原表证券数 | 池内已匹配 | 池内大类数 |
|---|---|---|---:|---:|---:|
| [2021年第3季度](https://www.capco.org.cn/#/services/articleDetails?categoryId=127&parentId=147&articleUrl=zsxfb/hyfl/hyfljg/d3117b49492844ecbe2c62215f43ade7.js) | 2021-11-11 | 2021-11-12 | 4,492 | 1,958 | 79 |
| [2023年上半年](https://www.capco.org.cn/#/services/articleDetails?categoryId=127&parentId=147&articleUrl=zsxfb/hyfl/hyfljg/46318a4cc28644fc9504c761540dc241.js) | 2024-02-08 | 2024-02-19 | 5,178 | 2,140 | 81 |
| [2023年下半年](https://www.capco.org.cn/#/services/articleDetails?categoryId=127&parentId=147&articleUrl=zsxfb/hyfl/hyfljg/0ca8986fa29344898e01e24b27948051.js) | 2024-04-03 | 2024-04-08 | 5,332 | 2,150 | 81 |
| [2024年上半年](https://www.capco.org.cn/#/services/articleDetails?categoryId=127&parentId=147&articleUrl=zsxfb/hyfl/hyfljg/7ec325221eb64b409772b5527c7f16a5.js) | 2024-09-30 | 2024-10-08 | 5,334 | 2,145 | 81 |
| [2024年下半年](https://www.capco.org.cn/#/services/articleDetails?categoryId=127&parentId=147&articleUrl=zsxfb/hyfl/hyfljg/a34890d258e6473b8b61593ffeb8a9cf.js) | 2025-04-18 | 2025-04-21 | 5,384 | 2,143 | 81 |
| [2025年上半年](https://www.capco.org.cn/#/services/articleDetails?categoryId=127&parentId=147&articleUrl=zsxfb/hyfl/hyfljg/29adc9e66d844d6fba0001bb2cdc529c.js) | 2025-09-30 | 2025-10-09 | 5,413 | 2,137 | 81 |
| [2025年下半年](https://www.capco.org.cn/#/services/articleDetails?categoryId=127&parentId=147&articleUrl=zsxfb/hyfl/hyfljg/d9221cd5eb1448e5956f0e9d84ecba89.js) | 2026-04-03 | 2026-04-07 | 5,463 | 2,134 | 81 |
| [2026年上半年](https://www.capco.org.cn/#/services/articleDetails?categoryId=127&parentId=147&articleUrl=zsxfb/hyfl/hyfljg/2e1b516684544cc7be7eab6f93f7dddc.js) | 2026-09-30 | 2026-10-08 | 5,521 | 2,131 | 81 |

在 2023 年 12 月 29 日首个选股信号日，所用协会目录中最新可用表为 2021 年三季度。192 只股票当时匹配不到分类。2023 年上半年的表于 2024 年 2 月 8 日发布，春节假期后的 2 月 19 日起才可用于本研究。开头一段行业归属存在较长滞后，评估早期的行业收益需要考虑这一点。后续公告仍有半年左右的间隔，行业变更不会实时反映。

## 数据提取与校验

1. 2026 年 12 月 29 日从上述目录获取历史公告。2021 年三季度按大类代码分块读取。其余七期按股票代码排序版 PDF 的六位股票代码划分行，读取两位大类代码与名称。同一行业跨行名称去除排版空白，沿用原表当期简称。
2. 第二遍从这七期按行业排序的独立附件按大类分块，逐一比对上市代码与大类代码，37,625 条证券记录全部一致。两种排序来自相同的发布机构，可用于检查提取过程。原始公告的事后更正风险仍然存在。
3. 用股票在各期公告日的挂牌代码匹配冻结池。中航电测变更代码后，使用 302132 查找，股票标识继续保存为 300114。只保留匹配到的行。按发布日期、冻结池顺序保存 UTF-8、LF 的 [v8-industry-history.csv](v8-industry-history.csv)。
4. 文件含 16,938 行数据，字段为 published、symbol、code、industry。代码列以字符串读取以保留前导零。通过 [memberships](../research/rotation/industry_history.py) 对齐交易日与股票，日常复算无需访问外部网站。

CSV 的 SHA-256 为 `3affaa2fd03e1ef13e863d676c2f1e0a08043bb74f4ce3f0bad1c2b1e34ead3a`。

| 原始附件 | SHA-256 |
|---|---|
| [2021年第3季度](https://www.capco.org.cn/upfile/upload/ueditor/uploadfile/202111/20211111/2021111119511636631513052058502.pdf) | `0e8af6662353037135bb8e8a08a409dcebea9c47f71e7e25b48fe66a24f8c62b` |
| [2023年上半年](https://sp.capco.org.cn:82/file/202603/hangyefenlei/2023shangban/2023shangbangupiaodaima.pdf) | `8202be2cb68ff2668d9efeb9f57ea3f98486e9ef50bb64870931715c0ca759ca` |
| [2023年下半年](https://sp.capco.org.cn:82/file/202603/hangyefenlei/2023xiaban/2023xiabangupiaodaima.pdf) | `759a6b11a6b1d5e757ae9b726d956210c1649c6cd7ffa8789d524fd235037b05` |
| [2024年上半年](https://sp.capco.org.cn:82/file/202603/hangyefenlei/2024shangban/2024shangbangupiaodaima.pdf) | `6f77eae4471d87715d62f388785f7a914615ae87fa7f394a851a2e86d1af28a3` |
| [2024年下半年](https://sp.capco.org.cn:82/file/202603/hangyefenlei/2024xiaban/hangyefenleigupiaodaima.pdf) | `e373ad9173b69c65291569c7d36679ee3e0cf85d03a03be61138f46692f41fa5` |
| [2025年上半年](https://sp.capco.org.cn:82/file/202603/hangyefenlei/2025shangban/hangyefenleigupiaodaima.pdf) | `b622b76b96d59611db36b01888cf6afd8cd711c5753a19ab8547e74bb0bb8228` |
| [2025年下半年](https://sp.capco.org.cn:82/file/202604/hangyefenlei/2025xiaban/2025xiabangupiaodaima.pdf) | `b1d0140572b20de11cd62ca478edb4da6e229928b216116df6345b3c2e461f58` |
| [2026年上半年](https://sp.capco.org.cn:82/file/202609/gwfile/2026shangbangupiaodaima.pdf) | `1f1862ae2199a82a3a35c62f16a7d576120bca97f3de608989c8897df9b6c8a6` |
