const currency = new Intl.NumberFormat('zh-CN', { maximumFractionDigits: 0 });
const priceFormat = new Intl.NumberFormat('zh-CN', { minimumFractionDigits: 2, maximumFractionDigits: 2 });
const percent = new Intl.NumberFormat('zh-CN', { style: 'percent', maximumFractionDigits: 2 });

let dashboardData = null;
let activeProfile = null;

function actionClass(action) {
  if (action === '买入') return 'buy';
  if (action === '增仓') return 'add';
  if (action === '卖出') return 'sell';
  if (action === '减仓') return 'reduce';
  return 'hold';
}

function renderCards(profile) {
  const summary = dashboardData.profiles[profile].summary;
  const cards = [
    ['持仓数量', `${summary.holding_count}`],
    ['目标仓位', percent.format(summary.target_exposure)],
    ['现金比例', percent.format(summary.cash_weight)],
    ['预计换手', percent.format(summary.turnover)],
    ['买入/增仓', `${summary.buy_count}`],
    ['卖出/减仓', `${summary.sell_count}`],
    ['目标金额', `¥${currency.format(summary.target_amount)}`],
    ['当前金额', `¥${currency.format(summary.current_amount)}`],
  ];
  document.getElementById('summaryCards').innerHTML = cards
    .map(([label, value]) => `<article class="card"><span>${label}</span><strong>${value}</strong></article>`)
    .join('');
}

function renderRows(profile) {
  const rows = dashboardData.profiles[profile].rows;
  document.getElementById('recommendationRows').innerHTML = rows
    .map((row) => {
      const cls = actionClass(row.action);
      const rank = row.rank ?? '-';
      const score = row.score === null ? '-' : Number(row.score).toFixed(6);
      const referencePrice = row.reference_price ? `¥${priceFormat.format(row.reference_price)}` : '-';
      const targetShares = row.target_shares ? `${currency.format(row.target_shares)} 股` : '-';
      return `<tr>
        <td><span class="badge ${cls}">${row.action}</span></td>
        <td>${rank}</td>
        <td>${row.ts_code}</td>
        <td>${row.name || '-'}</td>
        <td>${score}</td>
        <td>${percent.format(row.target_weight)}</td>
        <td>${referencePrice}</td>
        <td>${targetShares}</td>
        <td>¥${currency.format(row.rounded_amount || 0)}</td>
        <td>¥${currency.format(row.current_amount)}</td>
        <td>¥${currency.format(row.target_amount)}</td>
        <td>¥${currency.format(row.trade_amount)}</td>
      </tr>`;
    })
    .join('');
}

function setActiveProfile(profile) {
  activeProfile = profile;
  document.querySelectorAll('.tab').forEach((button) => {
    button.classList.toggle('active', button.dataset.profile === profile);
  });
  renderCards(profile);
  renderRows(profile);
}

function renderTabs() {
  const tabs = Object.keys(dashboardData.profiles);
  document.getElementById('profileTabs').innerHTML = tabs
    .map((profile) => `<button class="tab" data-profile="${profile}">${profile}</button>`)
    .join('');
  document.querySelectorAll('.tab').forEach((button) => {
    button.addEventListener('click', () => setActiveProfile(button.dataset.profile));
  });
  setActiveProfile(tabs[0]);
}

async function loadDashboard() {
  const response = await fetch('data/dashboard_data.json', { cache: 'no-store' });
  dashboardData = await response.json();
  document.getElementById('modelName').textContent = dashboardData.summary.model_name;
  document.getElementById('signalDate').textContent = dashboardData.summary.signal_date;
  document.getElementById('subtitle').textContent = `资金规模 ¥${currency.format(dashboardData.summary.capital)}，请选择方案查看调仓动作。`;
  renderTabs();
}

loadDashboard().catch((error) => {
  document.getElementById('subtitle').textContent = `加载失败：${error.message}`;
});
