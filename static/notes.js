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

const filters = document.querySelector('.filters')
if (filters) {
  const buttons = filters.querySelectorAll('button')
  const papers = document.querySelectorAll('.paper')
  filters.hidden = false
  for (const button of buttons) {
    button.onclick = () => {
      for (const item of buttons) item.setAttribute('aria-pressed', item === button)
      for (const paper of papers) {
        paper.hidden = button !== buttons[0] && paper.dataset.topic !== button.textContent
      }
    }
  }
}
