# 《三年之期·歪嘴龙王》18 镜连续短剧导演脚本与连贯性提示词圣经 (Storyboard & Continuity Bible)

> **制作引擎**: `llmoo` 原生 ROCm HIP 异构推理引擎 (AMD Radeon RX 7900 XTX 24GB)  
> **视频管线**: `LTX-Video-2B-v0.9-F16.gguf` (8-step Distilled Flow Matching + TeaCache) + `LTX-Video-VAE-BF16.safetensors` + `UMT5-XXL-Q4_K_M.gguf`  
> **语音管线**: `OuteTTS-0.3-500M` + 原生 C++ `WavTokenizer-Large-75-F16.gguf` (24 kHz 神经声码器 + 持久化 `SpeakerProfile` 角色音色锁)  
> **视觉连贯机制**: Rectified-Flow 边界隐变量锚定 (`seg_{k-1}.tail.lat -> seg_k --init-first-latent`, `boundary_strength=0.92`, `t=1` 时序羽化 `0.25`)；中段局部重拍启用双向首尾帧锚定 (`--init-first-latent seg_{k-1}.tail.lat --init-last-latent seg_{k+1}.head.lat`)。

---

## 一、全局视觉风格锚点 (Global Visual Lock)

所有 18 镜统一继承以下全局电影摄影词根，确保色温、胶片颗粒、景深与光照风格在跨镜切换时高度连贯：

- **Global Style Suffix**: `cinematic Chinese modern urban wuxia drama film still, 35mm anamorphic lens, rich chiaroscuro lighting with warm golden chandelier highlights and deep teal-crimson shadows, crisp facial detail, natural film grain, 24fps smooth cinematic motion, high dynamic range, consistent color grading`
- **Global Negative Prompt**: `blurry, lowres, deformed faces, extra limbs, watermark, text overlay, subtitle burn-in, cartoon, anime, flicker, overexposed white frame, blank screen, static freeze frame`
- **基准规格**: `512x320` (LTX 32×32 空间步长精确对齐), `frames ∈ {33, 41}` (LTX 8× 时序步长精确对齐 `1 + 8k`), `fps = 10`, 总时长 `67.4s` (18 镜 + 37 句多角色对白)。

---

## 二、8 大固定角色视觉锚点 & 声纹档案 (Character Bible)

| `character_id` | 角色名 | 锁定视觉锚点 (Visual Anchor) | 锁定音色档案 (Voice Profile & Default Temp) | 角色色标 |
| :--- | :--- | :--- | :--- | :--- |
| `linxuan` | 林轩·龙王 | 26 岁冷峻青年，洗白灰粗布长衫配深色布裤，棱角分明、黑短发微乱、双目深邃从容，终幕经典歪嘴睥睨一笑 | `dragon_hero_calm` · 低沉磁性、不怒自威青年男声 (`temp=0.65`) | `#f59e0b` |
| `shifu` | 青云山白眉道长师父 | 70 岁白眉银须老道长，洗旧靛青道袍，神采奕奕、爽朗威严 | `daoist_master_booming` · 苍劲洪亮、爽朗豪迈老道声 (`temp=0.72`) | `#38bdf8` |
| `wangmeifeng` | 王美凤·女主妈妈 | 50 岁珠光宝气中年贵妇，盘发、翡翠项链、钻戒、绛紫真丝旗袍披皮草，眼神刻薄势利 | `snobbish_matron_sharp` · 尖酸刻薄、高亢势利中年女声 (`temp=0.78`) | `#c084fc` |
| `suqingxue` | 苏清雪·女主 | 24 岁清丽优雅女子，黑色长直发，纯白修身真丝中长裙，焦急隐忍而温柔 | `heroine_gentle_urgent` · 清澈温柔、情绪饱满年轻女声 (`temp=0.68`) | `#fb7185` |
| `suzhennan` | 苏振南·苏老爷子 | 75 岁银发威严长者，暗红绣纹真丝唐装，面容刚毅沧桑 | `patriarch_gravitas` · 浑厚沧桑、气场稳重老者声 (`temp=0.62`) | `#94a3b8` |
| `zhaomingcheng` | 赵明诚·海归西医 | 32 岁傲慢男医生，油亮背头、金丝细框眼镜、挺括白大褂内搭深蓝西装红领带 | `arrogant_doctor_smug` · 轻浮自负、洋洋得意青年男声 (`temp=0.75`) | `#2dd4bf` |
| `yanqingcheng` | 燕倾城·红礼服豪门千金 | 27 岁冷艳霸气御姐，复古大波浪黑发、正红唇妆，绯红高定拖地长礼服配金胸针 | `heiress_commanding_cold` · 清冷威严、御姐气场女声 (`temp=0.64`) | `#ef4444` |
| `crowd` | 燕家黑西装护卫 / 苏家众人 | 八名黑西装墨镜壮硕护卫（整齐划一）及苏家豪门宾客群像 | `guards_and_crowd_chorus` · 齐声浑厚低沉护卫与众人惊呼 (`temp=0.70`) | `#60a5fa` |

---

## 三、18 镜连续分镜总表 (18-Shot Master Timeline)

| 镜号 | 起止时间 | 帧数/FPS | 场景与核心剧情 | 边界隐变量连贯衔接设计 | 配音台词数 |
| :--- | :--- | :--- | :--- | :--- | :---: |
| **Seg01** | `00:00.0–00:03.3` | `33f @ 10fps` | 青云山巅·三年之期被师父踹下山 | 起镜：晨光金雾青云山石阶，林轩握红锦婚书跃入流光云雾 | 2 |
| **Seg02** | `00:03.3–00:06.6` | `33f @ 10fps` | 持婚书拜帖步入江城苏家大厅 | 接 `Seg01.tail` 金雾光晕转场至苏家水晶吊灯大理石厅 | 2 |
| **Seg03** | `00:06.6–00:10.7` | `41f @ 10fps` | 丈母娘王美凤摔帖鄙夷看不起 | 接 `Seg02.tail` 大厅中景，王美凤夺过婚书狠狠摔向大理石地 | 2 |
| **Seg04** | `00:10.7–00:14.0` | `33f @ 10fps` | 苏老爷子突发怪疾昏倒 | 接 `Seg03.tail` 厅内冲突，苏老爷子捂胸惨白倒地、苏清雪扑救 | 2 |
| **Seg05** | `00:14.0–00:18.1` | `41f @ 10fps` | 海归西医赵明诚傲然登场称一针就好 | 接 `Seg04.tail` 慌乱人群，赵明诚提银色针箱推镜框傲然步入 | 2 |
| **Seg06** | `00:18.1–00:22.2` | `41f @ 10fps` | 林轩沉声警告“这一针下去必死”遭斥 | 接 `Seg05.tail` 沙发旁，林轩伸手拦腕沉声警告遭王美凤怒斥 | 2 |
| **Seg07** | `00:22.2–00:25.5` | `33f @ 10fps` | 西医施针老爷子诡异假醒 | 接 `Seg06.tail` 推开林轩瞬间，赵明诚扎针，老爷子突兀睁眼坐起 | 2 |
| **Seg08** | `00:25.5–00:29.6` | `41f @ 10fps` | 众人大喜群嘲林轩危言耸听 | 接 `Seg07.tail` 苏家众人拍手嘲讽，林轩负手静立岿然不动 | 2 |
| **Seg09** | `00:29.6–00:32.9` | `33f @ 10fps` | 林轩耸肩比划倒数 3、2、1 | 接 `Seg08.tail` 推近林轩中近景，耸肩抬手冷冷屈指倒数 3、2、1 | 2 |
| **Seg10** | `00:32.9–00:37.0` | `41f @ 10fps` | 老爷子猛然吐黑血昏死西医吓瘫 | 接 `Seg09.tail` 倒数落地，老爷子剧烈抽搐吐黑血倒地、赵明诚瘫坐 | 3 |
| **Seg11** | `00:37.0–00:41.1` | `41f @ 10fps` | 女主与众人跪地哭求林轩救命 | 接 `Seg10.tail` 混乱大厅，苏清雪白裙含泪跪求，苏家众人齐跪 | 2 |
| **Seg12** | `00:41.1–00:45.2` | `41f @ 10fps` | 林轩神色凛然施展太乙九针救活爷爷 | 接 `Seg11.tail` 林轩俯身摊开针布，金针连落泛起淡金真气救醒老爷子 | 2 |
| **Seg13** | `00:45.2–00:49.3` | `41f @ 10fps` | 丈母娘翻脸砸五百万支票让林轩滚 | 接 `Seg12.tail` 见老爷子无恙，王美凤瞬间翻脸掏五百万支票甩向林轩 | 2 |
| **Seg14** | `00:49.3–00:52.6` | `33f @ 10fps` | 红礼服女神燕倾城破门一脚踹飞丈母娘 | 接 `Seg13.tail` 厅门轰然撞开！绯红礼服燕倾城逆光破门凌空一脚踹飞王美凤 | 2 |
| **Seg15** | `00:52.6–00:56.7` | `41f @ 10fps` | 八名黑西装护卫半跪齐开钛合金保险箱 | 接 `Seg14.tail` 八名黑衣护卫列阵单膝跪地，齐开钛箱现钞票、金条、千年血参 | 2 |
| **Seg16** | `00:56.7–01:00.8` | `41f @ 10fps` | 燕倾城面向林轩双膝跪地高呼恭请龙王 | 接 `Seg15.tail` 燕倾城拂裙越过众人，正对林轩双膝跪地敬呼“江城燕家恭请龙王！” | 2 |
| **Seg17** | `01:00.8–01:04.1` | `33f @ 10fps` | 全场震惊失声齐呼“龙王？！” | 接 `Seg16.tail` 环摇众生相：王美凤呆若木鸡、苏清雪捂唇震撼、宾客齐声失呼 | 2 |
| **Seg18** | `01:04.1–01:08.2` | `41f @ 10fps` | 特写林轩负手睥睨经典歪嘴一笑定格 | 接 `Seg17.tail` 慢推林轩特写，金色轮廓光加身，嘴角缓缓勾起经典歪嘴龙王一笑定格 | 2 |

---

## 四、分镜台词与连续性导演提示词详情

### Seg01 · 青云山巅·三年之期被师父踹下山 (`00:00.0 – 00:03.3`)
- **视觉 Prompt**: `Wide dramatic dawn shot atop misty Qingyun Mountain stone terrace above sea of golden clouds, 70-year-old Taoist grandmaster with long white eyebrows and silver beard in weathered indigo Taoist robes laughs heartily and playfully kicks 26-year-old Chinese young man Lin Xuan in a faded ash-grey linen tunic and dark cloth trousers down the stone cloud steps while tossing a red brocade marriage scroll into his hand, dynamic camera tracking Lin Xuan leaping smoothly into swirling warm golden mist`
- **台词**:
  - `0.2s` `[shifu · 爽朗威严]`: “三年之期已到！臭小子，拿着婚书滚下山去！”
  - `1.9s` `[linxuan · 沉稳淡然]`: “老头子，别忘了替我看好山门。”

### Seg02 · 持婚书拜帖步入江城苏家大厅 (`00:03.3 – 00:06.6`)
- **视觉 Prompt**: `Seamless transition from swirling golden light into a lavish chandelier-lit Jiangcheng Su family marble banquet hall, 26-year-old Chinese young man Lin Xuan in faded ash-grey linen tunic and dark cloth trousers walks calmly across polished marble holding the red brocade marriage scroll, stark contrast against affluent guests in evening suits, 24-year-old graceful Chinese young woman Su Qingxue in an elegant pure-white silk midi dress turns with surprised eyes`
- **台词**:
  - `0.4s` `[linxuan · 从容不迫]`: “青云山林轩，奉师命持婚书前来拜会苏家。”
  - `2.0s` `[suqingxue · 惊讶温柔]`: “你就是爷爷当年定下婚约的林轩？”

### Seg03 · 丈母娘王美凤摔帖鄙夷看不起 (`00:06.6 – 00:10.7`)
- **视觉 Prompt**: `Medium dramatic shot inside the grand Su family marble banquet hall, 50-year-old haughty Chinese wealthy woman Wang Meifeng with updo hair, emerald jade necklace, diamond earrings and purple silk qipao with fur shawl snatches the red brocade marriage scroll from ash-grey linen-clad Lin Xuan, curls her lip in bitter scorn and aggressively throws the scroll onto the marble floor while white-dressed Su Qingxue watches anxiously`
- **台词**:
  - `0.2s` `[wangmeifeng · 尖酸刻薄]`: “哪来的乡巴佬！穿一身破粗布也敢攀附我苏家？”
  - `2.3s` `[wangmeifeng · 傲慢鄙夷]`: “这破婚书撕了算了，赶紧给我滚出去！”

### Seg04 · 苏老爷子突发怪疾昏倒 (`00:10.7 – 00:14.0`)
- **视觉 Prompt**: `Urgent handheld-style cinematic push inside the Su family marble hall, 75-year-old dignified silver-haired patriarch Su Zhennan in a dark burgundy embroidered silk Tang suit suddenly clutches his chest in severe agony, pale with sweat, staggering backward and collapsing onto a leather sofa as white-dressed Su Qingxue rushes forward to catch him while banquet guests gasp in panic`
- **台词**:
  - `0.2s` `[suzhennan · 痛苦虚弱]`: “呃……胸口好闷……喘不上气……”
  - `1.6s` `[suqingxue · 焦急惊慌]`: “爷爷！您怎么了！快叫医生啊！”

### Seg05 · 海归西医赵明诚傲然登场称一针就好 (`00:14.0 – 00:18.1`)
- **视觉 Prompt**: `Medium tracking shot in the chandelier-lit Su family hall, 32-year-old arrogant Chinese male doctor Zhao Mingcheng with slicked-back hair, gold-rimmed spectacles, crisp white medical coat over navy suit and red tie strides proudly through the parted crowd carrying a gleaming silver medical case, raising a shiny syringe with an overconfident smug smile`
- **台词**:
  - `0.2s` `[zhaomingcheng · 傲慢自负]`: “都让开！我是哈佛海归心脏专家赵明诚！”
  - `2.2s` `[zhaomingcheng · 洋洋得意]`: “放心，我这支进口特效针打下去，老爷子一针就好！”

### Seg06 · 林轩沉声警告“这一针下去必死”遭斥 (`00:18.1 – 00:22.2`)
- **视觉 Prompt**: `Tense two-shot beside the sofa in the Su family marble hall, ash-grey linen-clad Lin Xuan steps forward with piercing solemn eyes and calmly intercepts white-coated doctor Zhao Mingcheng's raised syringe wrist, while purple-qipao Wang Meifeng angrily points her finger in Lin Xuan's face shouting furiously as Zhao Mingcheng smirks with disdain`
- **台词**:
  - `0.2s` `[linxuan · 沉声凛然]`: “住手！老爷子是寒毒攻心，你这一针下去必死无疑！”
  - `2.2s` `[wangmeifeng · 暴跳如雷]`: “闭上你的乌鸦嘴！你一个穷酸小子懂什么医术？”

### Seg07 · 西医施针老爷子诡异假醒 (`00:22.2 – 00:25.5`)
- **视觉 Prompt**: `Dramatic close-medium shot beside the marble hall sofa, arrogant white-coated doctor Zhao Mingcheng shoves Lin Xuan aside and injects the glowing syringe into burgundy-Tang-suit patriarch Su Zhennan's arm, moments later the silver-haired elder's eyes snap open unnaturally wide as he gasps and sits upright under tense golden chandelier lighting`
- **台词**:
  - `0.2s` `[zhaomingcheng · 得意炫耀]`: “看好吧，什么叫现代医学奇迹！”
  - `1.8s` `[suzhennan · 恍惚喘息]`: “呼……我……醒过来了……”

### Seg08 · 众人大喜群嘲林轩危言耸听 (`00:25.5 – 00:29.6`)
- **视觉 Prompt**: `Wide reaction shot in the grand Su family banquet hall, wealthy Su family relatives burst into relieved applause and mocking laughter pointing scornfully at Lin Xuan, purple-qipao Wang Meifeng beams proudly next to smug white-coated doctor Zhao Mingcheng, while ash-grey linen-clad Lin Xuan stands completely calm with hands clasped behind his back`
- **台词**:
  - `0.2s` `[crowd · 哄笑群嘲]`: “哈哈！老爷子醒了！赵神医果然名不虚传！”
  - `2.1s` `[zhaomingcheng · 居高临下]`: “听见没？乡巴佬，还敢在这儿危言耸听？”

### Seg09 · 林轩耸肩比划倒数 3、2、1 (`00:29.6 – 00:32.9`)
- **视觉 Prompt**: `Intense cinematic close-medium shot of 26-year-old Lin Xuan in faded ash-grey linen tunic under dramatic chiaroscuro chandelier rim light, calmly shrugging his shoulders with cold amusement, raising his right hand and deliberately folding three fingers down one by one in an ominous slow countdown`
- **台词**:
  - `0.2s` `[linxuan · 冷峻戏谑]`: “那是回光返照。不信？我帮你们倒数。”
  - `1.9s` `[linxuan · 压迫倒数]`: “三、二、一。”

### Seg10 · 老爷子猛然吐黑血昏死西医吓瘫 (`00:32.9 – 00:37.0`)
- **视觉 Prompt**: `High-drama chaos shot in the Su family marble hall, silver-haired patriarch Su Zhennan in burgundy Tang suit violently convulses, spits dark black blood onto the floor and collapses unconscious on the sofa, white-coated doctor Zhao Mingcheng drops his syringe and scrambles backward onto the marble floor trembling in sheer terror as white-dressed Su Qingxue cries out`
- **台词**:
  - `0.1s` `[suzhennan · 剧痛呕血]`: “噗——！”
  - `1.4s` `[zhaomingcheng · 惊恐吓瘫]`: “不可能！这、这怎么可能！我治不了，快逃！”
  - `3.0s` `[suqingxue · 绝望哭喊]`: “爷爷没呼吸了！求求谁来救救爷爷！”

### Seg11 · 女主与众人跪地哭求林轩救命 (`00:37.0 – 00:41.1`)
- **视觉 Prompt**: `Emotional low-angle dramatic shot inside the grand Su family hall, 24-year-old graceful Su Qingxue in her pure-white silk dress drops onto both knees before ash-grey linen-clad Lin Xuan with tears glistening on her cheeks, panicked Su family relatives kneel behind her begging desperately while Lin Xuan looks down calmly`
- **台词**:
  - `0.2s` `[suqingxue · 含泪哭求]`: “林轩！我求求你，刚才是我妈不对，快救救爷爷吧！”
  - `2.3s` `[crowd · 惶恐求饶]`: “林神医！是我们有眼无珠，求您大人有大量出手相救！”

### Seg12 · 林轩神色凛然施展太乙九针救活爷爷 (`00:41.1 – 00:45.2`)
- **视觉 Prompt**: `Epic heroic close-medium shot in the Su family hall, ash-grey linen-clad Lin Xuan's eyes turn razor-sharp and solemn as he unrolls a cloth pouch and swiftly flicks nine gleaming golden acupuncture needles into burgundy-Tang-suit patriarch Su Zhennan's chest meridians, subtle warm golden qi shimmer radiating as Su Zhennan regains healthy color and takes a deep steady breath`
- **台词**:
  - `0.2s` `[linxuan · 凛然果决]`: “看在清雪的面子上，太乙九针——起！”
  - `2.4s` `[suzhennan · 劫后余生]`: “咳……好暖的真气！林小友，多谢救命之恩！”

### Seg13 · 丈母娘翻脸砸五百万支票让林轩滚 (`00:45.2 – 00:49.3`)
- **视觉 Prompt**: `Sharp dramatic medium shot in the Su family marble hall, purple-qipao Wang Meifeng with emerald jade necklace immediately turns ungrateful and arrogant again, rapidly tears a five-million-yuan bank cheque and forcefully slaps and flings it onto ash-grey linen-clad Lin Xuan's chest while sneering dismissively`
- **台词**:
  - `0.2s` `[wangmeifeng · 翻脸刻薄]`: “行了，你这赤脚医生不过瞎猫碰上死耗子！”
  - `2.2s` `[wangmeifeng · 盛气凌人]`: “这五百万支票赏你了，拿了钱立马退婚给我滚！”

### Seg14 · 红礼服女神燕倾城破门一脚踹飞丈母娘 (`00:49.3 – 00:52.6`)
- **视觉 Prompt**: `Explosive cinematic action entrance in the Su family banquet hall, massive carved mahogany double doors blast wide open backlit by golden spotlights, stunning 27-year-old heiress Yan Qingcheng with wavy black hair and floor-length haute-couture crimson evening gown storms in like a tempest and lands a devastating high-heel flying kick sending purple-qipao Wang Meifeng tumbling across the marble floor`
- **台词**:
  - `0.2s` `[yanqingcheng · 霸气暴怒]`: “放肆！谁给你的狗胆，敢用五百万羞辱他？！”
  - `2.1s` `[wangmeifeng · 惨叫惊怒]`: “哎哟！你敢打我？你知道我苏家是谁吗！”

### Seg15 · 八名黑西装护卫半跪齐开钛合金保险箱 (`00:52.6 – 00:56.7`)
- **视觉 Prompt**: `Grand symmetrical wide shot down the marble aisle of the Su family hall, eight disciplined muscular bodyguards in tailored black suits and dark sunglasses march in unison, drop smoothly onto one knee in two crisp rows, and snap open eight gleaming titanium briefcases overflowing with neat stacks of banknotes, shining gold bullion bars, and a luminous crimson thousand-year blood-ginseng root in black velvet`
- **台词**:
  - `0.3s` `[crowd · 整齐洪亮]`: “燕家护卫队到！恭献十亿彩礼、赤金百条、千年血参！”
  - `2.4s` `[wangmeifeng · 震撼颤抖]`: “天哪……金条、千年血参……这、这是江城第一豪门燕家？！”

### Seg16 · 燕倾城面向林轩双膝跪地高呼“江城燕家恭请龙王！” (`00:56.7 – 01:00.8`)
- **视觉 Prompt**: `Majestic cinematic medium-wide shot under warm golden chandelier rays, crimson-evening-gown heiress Yan Qingcheng sweeps gracefully past the stunned Su family, gathers the flowing crimson skirt and kneels reverently on both knees directly before ash-grey linen-clad Lin Xuan with her head bowed in utmost devotion, eight black-suited bodyguards bowing behind her`
- **台词**:
  - `0.3s` `[yanqingcheng · 恭敬铿锵]`: “三年之期已满！江城燕家燕倾城，携全体上下——”
  - `2.3s` `[yanqingcheng · 震彻大厅]`: “恭请龙王归位！”

### Seg17 · 全场震惊失声齐呼“龙王？！” (`01:00.8 – 01:04.1`)
- **视觉 Prompt**: `Dynamic sweeping reaction shot across the chandelier-lit Su family marble hall, purple-qipao Wang Meifeng sits stunned on the floor pale with terror, white-dressed Su Qingxue covers her lips with wide awestruck eyes, silver-haired patriarch Su Zhennan rises in deep shock, and every banquet guest stares wide-eyed in breathless disbelief`
- **台词**:
  - `0.2s` `[crowd · 全场惊呼]`: “龙、龙王？！他就是传说中的北境龙王？！”
  - `1.9s` `[suqingxue · 震撼失神]`: “林轩……你竟然真的是龙王……”

### Seg18 · 镜头特写林轩负手睥睨经典歪嘴一笑定格！ (`01:04.1 – 01:08.2`)
- **视觉 Prompt**: `Iconic epic slow push-in close-up of 26-year-old Dragon King Lin Xuan standing tall in his faded ash-grey linen tunic with hands clasped behind his back, dramatic golden halo rim light outlining his sharp jawline while crimson-gowned Yan Qingcheng and kneeling guards softly blur in the warm bokeh background, the corner of Lin Xuan's mouth slowly curling upward into the legendary confident crooked Dragon King smirk, holding a powerful triumphant cinematic freeze`
- **台词**:
  - `0.3s` `[linxuan · 睥睨沉稳]`: “呵，三年蛰伏已过。这江城的天……”
  - `2.3s` `[linxuan · 经典歪嘴]`: “该变了。”
