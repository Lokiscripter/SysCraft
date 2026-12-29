# 交互式 HTML 实验台（`interactive`）运行时协议与模板参考

本参考手册由 [`syscraft-visual-asset`](../SKILL.md) 按需加载，定义 `content/<pillar>/assets/<topic>-lab.html` 与阅读器宿主之间必须实现的全部运行时契约。

---

## 1. Markdown 引用语法与宿主能力

````markdown
```interactive title="演示图注标题" height="720"
./assets/<topic>-lab.html
```
````

- **围栏属性**：`title="..."`（渲染于顶部工具栏与底部 `<figcaption>`）；`height="720"` 可选（初始高度，默认 `680`，钳位在 `320–1400` px）。
- **有效路径行**：围栏内取首个非空、非 `%%` 注释行，必须为 `content/<pillar>/assets/*.html` 相对路径。
- **双语复用**：`<slug>.en.md` 引用**完全相同**的 `./assets/<topic>-lab.html`，仅翻译 `title="..."`。
- **宿主隔离与懒加载**：构建期非 eager 懒加载（对首页与其他文章零体积开销，兼容 `vite dev`、`vite build` 与 `VITE_SINGLEFILE=1`），运行于 `sandbox="allow-scripts" loading="lazy"` 的 `srcdoc` `<iframe>`，宿主自带「展开全屏（`94vw × 90vh`）」「新窗口打开」「重置」按钮。

---

## 2. 体积、离线自包含与脱敏红线

1. **归档与命名**：`content/<pillar>/assets/<topic>-lab.html`（ASCII 小写短横线）。
2. **体积预算**：目标 `< 120 KB`，`> 200 KB` 巡检警告，`> 400 KB` 阻断提交。
3. **零外部强依赖**：纯原生 HTML / CSS / SVG / JS 单文件，**禁止**加载外部 CDN 脚本或远程字体，统一使用本地/系统字体栈。
4. **公开脱敏**：排查源码、注释与默认示例数据，严禁残留内部项目名、私有仓库路径、内网地址或敏感标识。

---

## 3. 必接三大运行时通信协议

### 3.1 双主题同步（`syscraft-theme`）

CSS 须同时定义 `:root`（Warm Alabaster 浅色）与 `html[data-theme="dark"]`（Warm Charcoal 暗色）。宿主挂载时注入初始 `data-theme`，切换主题时发送消息：

```js
window.addEventListener('message', (e) => {
  if (e.data && e.data.type === 'syscraft-theme' && (e.data.theme === 'dark' || e.data.theme === 'light')) {
    document.documentElement.setAttribute('data-theme', e.data.theme);
  }
});
```

### 3.2 双语实时同步（`syscraft-lang`）

宿主挂载时在 `<html>` 注入初始 `data-lang="zh|en"`，切换语言时既发送 `postMessage({ type: 'syscraft-lang', lang })`，也由桥接脚本更新 `data-lang` 并派发 `CustomEvent('syscraft-lang', { detail: { lang } })`。实验台切换语言时必须**保持当前播放状态、选中节点与主题不变**，重渲染后立刻调用 `reportHeight()`：

```js
const applyLang = (lang) => {
  if (lang !== 'zh' && lang !== 'en') return;
  document.documentElement.setAttribute('data-lang', lang);
  document.documentElement.lang = lang === 'en' ? 'en' : 'zh-CN';
  renderAll();
  reportHeight();
};

window.addEventListener('message', (e) => {
  if (e.data && e.data.type === 'syscraft-lang') applyLang(e.data.lang);
});
window.addEventListener('syscraft-lang', (e) => applyLang(e.detail?.lang));
```

### 3.3 自适应高度上报（`syscraft-resize`）

宿主挂载时注入 `window.__SYSCRAFT_FRAME_ID__`。实验台须用 `ResizeObserver` 监听根容器高度变化并上报，消除双滚动条并触发阅读器重算右侧 TOC 锚点：

```js
const reportHeight = () => {
  const h = Math.ceil(document.documentElement.scrollHeight);
  window.parent?.postMessage(
    { type: 'syscraft-resize', id: window.__SYSCRAFT_FRAME_ID__ || '', height: h },
    '*',
  );
};

new ResizeObserver(reportHeight).observe(document.documentElement);
window.addEventListener('load', reportHeight);
```

---

## 4. 双宽度响应式布局验收要点

- **正文窄栏（~`700px`）**：主画布与检视/控制面板自动纵向堆叠，不出现横向滚动条或按钮换行挤压。
- **全屏弹窗（`94vw`，最大 `1480px`）**：宽屏自动展开为多列工作区，SVG 节点标签与公式在中/英文模式下均无重叠或裁切。
