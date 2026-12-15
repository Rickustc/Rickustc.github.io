const root = document.documentElement
const theme = document.querySelector('#theme')
const moon = theme.innerHTML
function repaint() {
  theme.innerHTML = root.dataset.theme === 'dark'
    ? '<svg viewBox="0 0 24 24"><circle cx="12" cy="12" r="4"/><path d="M12 2v2m0 16v2M2 12h2m16 0h2M5 5l2 2m10 10 2 2M5 19l2-2M17 7l2-2"/></svg>' : moon
}
theme.onclick = () => {
  root.dataset.theme = root.dataset.theme === 'dark' ? 'light' : 'dark'
  try { localStorage.setItem('theme', root.dataset.theme) } catch {}
  repaint()
}

repaint()
const field = document.querySelector('input[type=search]')
if(field){
  const rows = [...document.querySelectorAll('.row')]
  field.oninput = () => {
    const query = field.value.trim().toLowerCase()
    for(const row of rows) row.hidden = !(row.textContent+' '+row.dataset.index).toLowerCase().includes(query)
    document.querySelector('#empty').hidden = rows.some(row=>!row.hidden)
  }
  document.addEventListener('keydown',e=>{
    if(e.key==='/' && !e.metaKey && !e.ctrlKey && document.activeElement!==field){
      e.preventDefault()
      field.focus()
    }
  })
}

for (const code of document.querySelectorAll('.body .highlight pre > code')) {
  const pre = code.parentElement
  const bar = document.createElement('div')
  bar.className = 'editor-bar'
  const name = document.createElement('strong')
  const lang = code.dataset.lang || 'code'
  name.textContent = lang.charAt(0).toUpperCase() + lang.slice(1)
  const wrap = document.createElement('button')
  wrap.type = 'button'
  wrap.textContent = '自动换行'
  wrap.setAttribute('aria-pressed', 'false')
  wrap.onclick = () => {
    wrap.setAttribute('aria-pressed', String(pre.classList.toggle('wrap')))
    pre.scrollLeft = 0
  }
  const copy = document.createElement('button')
  copy.type = 'button'
  copy.textContent = '复制'
  copy.setAttribute('aria-live', 'polite')
  let timer
  copy.onclick = async () => {
    try {
      await navigator.clipboard.writeText(code.textContent)
      copy.textContent = '已复制'
    } catch {
      const selection = window.getSelection()
      selection.selectAllChildren(code)
      copy.textContent = '请手动复制'
    }
    clearTimeout(timer)
    timer = setTimeout(() => { copy.textContent = '复制' }, 2200)
  }
  bar.append(name, wrap, copy)
  pre.before(bar)
}
