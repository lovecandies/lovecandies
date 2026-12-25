<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/hero-dark.svg" />
  <source media="(prefers-color-scheme: light)" srcset="assets/hero-light.svg" />
  <img src="assets/hero-light.svg" width="100%" alt="Lcandies · Java Backend × Agent Engineering × Embodied AI" />
</picture>

<a href="https://github.com/lovecandies">
  <img src="https://readme-typing-svg.demolab.com?font=JetBrains+Mono&weight=600&size=20&duration=2800&pause=900&color=E0488F&center=true&vCenter=true&width=640&lines=Evidence+first%2C+then+let+the+Agent+reason.;Async+pipelines+that+fail+loudly+and+recover+safely.;Fixing+eval+%26+data+bugs+in+robot+learning+repos.;Sweet+code%2C+solid+systems.+%F0%9F%8D%AC" alt="Typing intro" />
</a>

<p>
  <a href="#about">About 关于</a> ·
  <a href="#projects">Projects 项目</a> ·
  <a href="#open-source">Open Source 开源</a> ·
  <a href="#tech-stack">Tech Stack 技术栈</a> ·
  <a href="#activity">Activity 数据</a> ·
  <a href="#contact">Contact 联系</a>
</p>

<a href="mailto:3193325584@qq.com"><img src="https://img.shields.io/badge/Email-3193325584%40qq.com-E0488F?style=for-the-badge&logo=maildotru&logoColor=white" alt="Email" /></a> <img src="https://komarev.com/ghpvc/?username=lovecandies&label=PROFILE%20VIEWS&color=7357E0&style=for-the-badge" alt="Profile views" /> <a href="https://github.com/lovecandies?tab=followers"><img src="https://img.shields.io/github/followers/lovecandies?style=for-the-badge&logo=github&label=Followers&color=0E9F8E" alt="Followers" /></a>

</div>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/divider-dark.svg" />
  <source media="(prefers-color-scheme: light)" srcset="assets/divider-light.svg" />
  <img src="assets/divider-light.svg" width="100%" alt="" />
</picture>

<a id="about"></a>

## 🍬 About · 关于我

```yaml
handle   : lovecandies (Lcandies)
role     : Java Backend × Agent Engineer
focus    : AIOps · RAG · Async Systems · Embodied AI / Robot Learning
building : AxiomOps — evidence-driven multi-agent incident diagnosis
contrib  : LeRobot · ManiSkill · RoboTwin · N0-VTLA · FastEmbed
```

- **Evidence before answers · 证据先于结论**：Agent 读取类型化证据、推理并给出可追溯的结论，猜测和事实分开放。
- **Agents think, backends act · 推理与执行分离**：恢复、写入这类动作交给可审计、可幂等、可回滚的后端流程，经过审批与策略门禁。
- **Reproduce, then fix · 先复现再修复**：每个修复都配一个能失败的回归测试，在开源仓库里也一样。

<a id="projects"></a>

## 🛠️ Featured Projects · 代表项目

<table width="100%">
<tr>
<td width="50%" valign="top">

### [<img src="https://img.shields.io/badge/01-E0488F?style=flat-square" alt="01" /> AxiomOps](https://github.com/lovecandies/AxiomOps)

**证据驱动的多 Agent 智能故障诊断与安全恢复系统**

把告警转成类型化 Evidence，用 LangGraph 编排多 Agent RCA，再经独立验证、人工审批和后端策略门禁执行安全恢复。配有可复现的故障实验环境与 Ground Truth 评测。

`Python` · `FastAPI` · `LangGraph` · `Prometheus` · `Docker Compose`

<img src="https://img.shields.io/github/last-commit/lovecandies/AxiomOps?style=flat-square&color=7357E0&label=updated&labelColor=1B1530" alt="AxiomOps updated" />

</td>
<td width="50%" valign="top">

### [<img src="https://img.shields.io/badge/02-7357E0?style=flat-square" alt="02" /> OmniVID](https://github.com/lovecandies/OmniVID)

**长视频 AI 知识平台**

分片上传与秒传 → Outbox + RocketMQ 异步解析 → ffmpeg / Whisper.cpp 转写 → 结构化总结 → Qdrant 检索与带时间戳引用的 RAG 问答 → 文档导出与运行诊断。

`Java 21` · `Spring Boot 3` · `RocketMQ` · `MySQL` · `Qdrant`

<img src="https://img.shields.io/github/stars/lovecandies/OmniVID?style=flat-square&color=E0488F&label=stars&labelColor=1B1530" alt="OmniVID stars" /> <img src="https://img.shields.io/github/last-commit/lovecandies/OmniVID?style=flat-square&color=7357E0&label=updated&labelColor=1B1530" alt="OmniVID updated" />

</td>
</tr>
</table>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/divider-dark.svg" />
  <source media="(prefers-color-scheme: light)" srcset="assets/divider-light.svg" />
  <img src="assets/divider-light.svg" width="100%" alt="" />
</picture>

<a id="open-source"></a>

## 🤖 Open Source · 开源贡献

| # | Project | Stars | What I worked on | PRs |
| :-: | --- | :-: | --- | :-: |
| 01 | [**LeRobot**](https://github.com/huggingface/lerobot) · huggingface | <img src="https://img.shields.io/github/stars/huggingface/lerobot?style=flat-square&label=%E2%98%85&color=E0488F" alt="LeRobot stars" /> | 评测指标与回合边界、录制视频上限、训练恢复时的增强 RNG、动作队列锚点、EnvHub 仿真环境 | [view](https://github.com/huggingface/lerobot/pulls?q=is%3Apr+author%3Alovecandies) |
| 02 | [**ManiSkill**](https://github.com/mani-skill/ManiSkill) · mani-skill | <img src="https://img.shields.io/github/stars/mani-skill/ManiSkill?style=flat-square&label=%E2%98%85&color=7357E0" alt="ManiSkill stars" /> | 修复运动规划多 worker 的随机种子冲突 | [view](https://github.com/mani-skill/ManiSkill/pulls?q=is%3Apr+author%3Alovecandies) |
| 03 | [**RoboTwin**](https://github.com/RoboTwin-Platform/RoboTwin) · RoboTwin-Platform | <img src="https://img.shields.io/github/stars/RoboTwin-Platform/RoboTwin?style=flat-square&label=%E2%98%85&color=0E9F8E" alt="RoboTwin stars" /> | 任务成功判定的接触检测、物体惯量参数 | [view](https://github.com/RoboTwin-Platform/RoboTwin/pulls?q=is%3Apr+author%3Alovecandies) |
| 04 | [**N0-VTLA**](https://github.com/neoteai/N0-VTLA) · neoteai | <img src="https://img.shields.io/github/stars/neoteai/N0-VTLA?style=flat-square&label=%E2%98%85&color=E9A80B" alt="N0-VTLA stars" /> | 数据转换防误删原始数据集、归一化输入校验 | [view](https://github.com/neoteai/N0-VTLA/pulls?q=is%3Apr+author%3Alovecandies) |
| 05 | [**FastEmbed**](https://github.com/qdrant/fastembed) · qdrant | <img src="https://img.shields.io/github/stars/qdrant/fastembed?style=flat-square&label=%E2%98%85&color=E0488F" alt="FastEmbed stars" /> | BM25 土耳其语大小写规则 | [view](https://github.com/qdrant/fastembed/pulls?q=is%3Apr+author%3Alovecandies) |

<a id="tech-stack"></a>

## ⚙️ Tech Stack · 技术栈

<div align="center">

**Backend**

<img src="https://skillicons.dev/icons?i=java,spring,mysql,redis,docker,linux,git&perline=7" alt="Backend stack" />

**AI / Agent / Robotics**

<img src="https://skillicons.dev/icons?i=python,fastapi,pytorch,prometheus&perline=7" alt="AI stack" />

<img src="https://img.shields.io/badge/RocketMQ-D77310?style=flat-square&logo=apacherocketmq&logoColor=white" alt="RocketMQ" />
<img src="https://img.shields.io/badge/MyBatis-1B1530?style=flat-square" alt="MyBatis" />
<img src="https://img.shields.io/badge/LangGraph-1C3C3C?style=flat-square&logo=langchain&logoColor=white" alt="LangGraph" />
<img src="https://img.shields.io/badge/LangChain4j-7357E0?style=flat-square" alt="LangChain4j" />
<img src="https://img.shields.io/badge/Qdrant-E0488F?style=flat-square" alt="Qdrant" />
<img src="https://img.shields.io/badge/LeRobot-FFD21E?style=flat-square&logo=huggingface&logoColor=black" alt="LeRobot" />
<img src="https://img.shields.io/badge/ManiSkill-0E9F8E?style=flat-square" alt="ManiSkill" />

</div>

<a id="activity"></a>

## 📈 Activity · 数据

<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://github-readme-stats.vercel.app/api?username=lovecandies&show_icons=true&include_all_commits=true&hide_border=true&bg_color=0B0918&title_color=FF6FB5&icon_color=5EEAD4&text_color=F4EFFF&ring_color=A78BFA" />
  <img height="170" src="https://github-readme-stats.vercel.app/api?username=lovecandies&show_icons=true&include_all_commits=true&hide_border=true&bg_color=FFF7FB&title_color=E0488F&icon_color=0E9F8E&text_color=251B3A&ring_color=7357E0" alt="GitHub stats" />
</picture>
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://streak-stats.demolab.com?user=lovecandies&hide_border=true&background=0B0918&ring=A78BFA&fire=FF6FB5&currStreakNum=F4EFFF&sideNums=F4EFFF&currStreakLabel=5EEAD4&sideLabels=A79FC8&dates=6E6694" />
  <img height="170" src="https://streak-stats.demolab.com?user=lovecandies&hide_border=true&background=FFF7FB&ring=7357E0&fire=E0488F&currStreakNum=251B3A&sideNums=251B3A&currStreakLabel=0E9F8E&sideLabels=5E537A&dates=9A90B3" alt="GitHub streak" />
</picture>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/lovecandies/lovecandies/output/github-contribution-grid-snake-dark.svg" />
  <source media="(prefers-color-scheme: light)" srcset="https://raw.githubusercontent.com/lovecandies/lovecandies/output/github-contribution-grid-snake.svg" />
  <img src="https://raw.githubusercontent.com/lovecandies/lovecandies/output/github-contribution-grid-snake.svg" width="100%" alt="Contribution snake" />
</picture>

</div>

<a id="contact"></a>

## 📮 Contact · 联系

- Email：[3193325584@qq.com](mailto:3193325584@qq.com)
- GitHub：[@lovecandies](https://github.com/lovecandies)
- 欢迎交流 Agent 工程、AIOps、RAG 和机器人学习，也欢迎在我的 PR 下面留评审意见。

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/footer-dark.svg" />
  <source media="(prefers-color-scheme: light)" srcset="assets/footer-light.svg" />
  <img src="assets/footer-light.svg" width="100%" alt="Sweet code, solid systems." />
</picture>
