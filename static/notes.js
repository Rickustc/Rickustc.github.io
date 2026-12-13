const root = document.documentElement
const theme = document.querySelector('#theme')
const graph = document.querySelector('canvas')
const moon = theme.innerHTML
function repaint() {
  theme.innerHTML = root.dataset.theme === 'dark'
    ? '<svg viewBox="0 0 24 24"><circle cx="12" cy="12" r="4"/><path d="M12 2v2m0 16v2M2 12h2m16 0h2M5 5l2 2m10 10 2 2M5 19l2-2M17 7l2-2"/></svg>' : moon
  if (graph) drawSurface()
}
theme.onclick = () => {
  root.dataset.theme = root.dataset.theme === 'dark' ? 'light' : 'dark'
  try { localStorage.setItem('theme', root.dataset.theme) } catch {}
  repaint()
}

// A projected, sampled surface. Draw back to front to hide the far slopes.
function drawSurface() {
  const c = graph.getContext('2d')
  const color = name => getComputedStyle(root).getPropertyValue('--'+name)
  c.setTransform(2,0,0,2,0,0)
  c.clearRect(0,0,540,280)
  c.fillStyle = color('accent')
  c.globalAlpha = .22
  for(let i=25;i<530;i+=14) for(let j=16;j<270;j+=14)c.fillRect(i,j,1.4,1.4)
  c.globalAlpha=1
  function point(i,j) {
    const peak=(x,y,w,h)=>Math.exp(-(((i-x)/w)**2+((j-y)/h)**2))
    const z=145*peak(29,12,8,8)+78*peak(12,22,7,6)+44*peak(40,23,6,6)
    return [186+i*7.26-j*4.99,111+i*1.48+j*2.88-z]
  }
  c.lineWidth=.85
  c.strokeStyle=color('accent')
  for(let j=0;j<31;j++) {
    for(let i=0;i<45;i++) {
      c.beginPath()
      for(const [u,v] of [[i,j],[i+1,j],[i+1,j+1],[i,j+1]]) c.lineTo(...point(u,v))
      c.closePath()
      c.fillStyle=color('bg')
      c.fill()
      c.fillStyle=color('accent')
      c.globalAlpha=.04+.32*(point(i,j)[1]-point(i+1,j)[1]+17)/34
      c.fill()
      c.globalAlpha=.73
      c.stroke()
      c.globalAlpha=1
    }
  }
  for(const [i,j] of [[29,12],[12,22],[40,23]]) {
    const [x,y]=point(i,j)
    c.fillStyle=color('hot')
    c.beginPath(); c.arc(x,y,4.5,0,Math.PI*2); c.fill()
    c.globalAlpha=.18
    c.beginPath(); c.arc(x,y,10,0,Math.PI*2); c.fill()
    c.globalAlpha=1
  }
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
