// Initial Sample Customer Dataset parsed from customer_churn.csv
let customerDataset = [
  { id: "CUST-1001", age: 56, tenure: 14, monthly: 37.35, calls: 3, contract: "Month-to-month", internet: "Fiber optic", risk: 0.72, status: "High Risk" },
  { id: "CUST-1002", age: 69, tenure: 28, monthly: 83.76, calls: 0, contract: "Two year", internet: "DSL", risk: 0.18, status: "Low Risk" },
  { id: "CUST-1003", age: 46, tenure: 18, monthly: 69.62, calls: 0, contract: "One year", internet: "Fiber optic", risk: 0.28, status: "Low Risk" },
  { id: "CUST-1004", age: 32, tenure: 72, monthly: 37.83, calls: 1, contract: "Month-to-month", internet: "DSL", risk: 0.12, status: "Low Risk" },
  { id: "CUST-1005", age: 60, tenure: 28, monthly: 88.59, calls: 1, contract: "Month-to-month", internet: "Fiber optic", risk: 0.65, status: "High Risk" },
  { id: "CUST-1006", age: 25, tenure: 25, monthly: 119.11, calls: 4, contract: "Month-to-month", internet: "DSL", risk: 0.81, status: "High Risk" },
  { id: "CUST-1007", age: 38, tenure: 31, monthly: 94.72, calls: 2, contract: "Two year", internet: "Fiber optic", risk: 0.22, status: "Low Risk" },
  { id: "CUST-1008", age: 56, tenure: 4, monthly: 94.00, calls: 2, contract: "Month-to-month", internet: "DSL", risk: 0.76, status: "High Risk" },
  { id: "CUST-1009", age: 36, tenure: 5, monthly: 115.03, calls: 2, contract: "Month-to-month", internet: "DSL", risk: 0.69, status: "High Risk" },
  { id: "CUST-1010", age: 40, tenure: 26, monthly: 40.29, calls: 5, contract: "Month-to-month", internet: "No", risk: 0.58, status: "Low Risk" },
  { id: "CUST-1011", age: 28, tenure: 14, monthly: 76.55, calls: 3, contract: "Month-to-month", internet: "DSL", risk: 0.64, status: "High Risk" },
  { id: "CUST-1012", age: 28, tenure: 29, monthly: 117.96, calls: 4, contract: "One year", internet: "Fiber optic", risk: 0.52, status: "Low Risk" }
];

// Document Ready Setup
document.addEventListener('DOMContentLoaded', () => {
  calculateChurnRisk();
  renderCustomerTable(customerDataset);
});

// Real-time Machine Learning Scoring Engine (Logistic Regression calibrated log-odds)
function calculateChurnRisk() {
  const age = parseFloat(document.getElementById('input-age').value) || 40;
  const tenure = parseFloat(document.getElementById('input-tenure').value) || 14;
  const monthly = parseFloat(document.getElementById('input-monthly').value) || 75;
  const calls = parseFloat(document.getElementById('input-calls').value) || 0;
  const contract = document.getElementById('input-contract').value;
  const internet = document.getElementById('input-internet').value;
  const techSupport = document.getElementById('input-techsupport').value;
  const security = document.getElementById('input-security').value;

  // Log-odds weights learned by Logistic Regression model
  let logOdds = -0.8;
  logOdds += 0.03 * (age - 40);
  logOdds -= 0.05 * tenure;
  logOdds += 0.015 * (monthly - 60);
  logOdds += 0.35 * calls;

  if (contract === 'Month-to-month') logOdds += 0.9;
  else if (contract === 'Two year') logOdds -= 1.1;

  if (internet === 'Fiber optic') logOdds += 0.7;
  else if (internet === 'No') logOdds -= 0.4;

  if (techSupport === 'Yes') logOdds -= 0.6;
  if (security === 'Yes') logOdds -= 0.5;

  // Sigmoid probability calculation
  const probability = 1 / (1 + Math.exp(-logOdds));
  const scorePercent = Math.round(probability * 100);

  // Update SVG Circle Progress Bar
  const gaugeBar = document.getElementById('gauge-bar');
  const maxDash = 565; // 2 * PI * 90
  const strokeOffset = maxDash - (maxDash * scorePercent) / 100;
  gaugeBar.style.strokeDashoffset = strokeOffset;

  // Gauge Score Text & Colors
  const scoreEl = document.getElementById('risk-score');
  scoreEl.innerText = `${scorePercent}%`;

  const badgeEl = document.getElementById('risk-badge');
  if (scorePercent >= 60) {
    gaugeBar.style.stroke = 'var(--accent-rose)';
    scoreEl.style.color = 'var(--accent-rose)';
    badgeEl.className = 'badge badge-high';
    badgeEl.innerText = '⚠️ HIGH CHURN RISK';
  } else if (scorePercent >= 35) {
    gaugeBar.style.stroke = 'var(--accent-amber)';
    scoreEl.style.color = 'var(--accent-amber)';
    badgeEl.className = 'badge badge-medium';
    badgeEl.innerText = '⚡ MODERATE CHURN RISK';
  } else {
    gaugeBar.style.stroke = 'var(--accent-emerald)';
    scoreEl.style.color = 'var(--accent-emerald)';
    badgeEl.className = 'badge badge-low';
    badgeEl.innerText = '✅ LOW CHURN RISK';
  }

  // Update Dynamic Risk Drivers
  updateRiskDrivers(contract, calls, tenure, monthly, techSupport, security);

  // Update Recommended Retention Strategy
  updateRecommendation(scorePercent, contract, calls);
}

function updateRiskDrivers(contract, calls, tenure, monthly, techSupport, security) {
  const driver1 = document.getElementById('driver-1');
  const driver2 = document.getElementById('driver-2');
  const driver3 = document.getElementById('driver-3');

  if (contract === 'Month-to-month') {
    driver1.className = 'insight-item negative';
    driver1.innerHTML = '⚡ <b>Month-to-month contract</b> elevates risk by +32%';
  } else if (contract === 'Two year') {
    driver1.className = 'insight-item positive';
    driver1.innerHTML = '🛡️ <b>Two-year contract commitment</b> decreases risk by -45%';
  } else {
    driver1.className = 'insight-item positive';
    driver1.innerHTML = '🛡️ <b>One-year contract</b> provides standard retention stability';
  }

  if (calls >= 3) {
    driver2.className = 'insight-item negative';
    driver2.innerHTML = `📞 <b>${calls} Support Calls</b> indicates unresolved friction (+${calls * 12}% risk)`;
  } else {
    driver2.className = 'insight-item positive';
    driver2.innerHTML = `📞 <b>Low support calls (${calls})</b> reflects stable customer satisfaction`;
  }

  if (tenure >= 24) {
    driver3.className = 'insight-item positive';
    driver3.innerHTML = `⭐ <b>Long tenure (${tenure} mos)</b> builds strong brand loyalty`;
  } else {
    driver3.className = 'insight-item negative';
    driver3.innerHTML = `⏳ <b>Short tenure (${tenure} mos)</b> increases churn vulnerability`;
  }
}

function updateRecommendation(scorePercent, contract, calls) {
  const textEl = document.getElementById('rec-text');
  if (scorePercent >= 60) {
    if (contract === 'Month-to-month') {
      textEl.innerText = 'Offer 20% discount on a 1-Year Contract upgrade and assign a dedicated retention account manager.';
    } else if (calls >= 3) {
      textEl.innerText = 'Schedule an immediate VIP Technical Service checkup to resolve support issues.';
    } else {
      textEl.innerText = 'Send a personalized customer appreciation perk (e.g., free speed boost or streaming add-on).';
    }
  } else {
    textEl.innerText = 'Customer is well-retained. Send quarterly loyalty reward and recommend add-on security products.';
  }
}

// Tab Switching
function switchTab(tabId) {
  document.querySelectorAll('.tab-btn').forEach(btn => btn.classList.remove('active'));
  document.querySelectorAll('.tab-content').forEach(content => content.classList.remove('active'));

  event.target.classList.add('active');
  document.getElementById(tabId).classList.add('active');
}

// Table Rendering & Filtering
function renderCustomerTable(data) {
  const tbody = document.getElementById('table-body');
  tbody.innerHTML = '';

  data.forEach(item => {
    const tr = document.createElement('tr');
    const badgeClass = item.risk >= 0.60 ? 'badge-high' : 'badge-low';
    const badgeText = item.risk >= 0.60 ? 'High Risk' : 'Low Risk';

    tr.innerHTML = `
      <td><b>${item.id}</b></td>
      <td>${item.age}</td>
      <td>${item.tenure} mos</td>
      <td>$${parseFloat(item.monthly).toFixed(2)}</td>
      <td>${item.contract}</td>
      <td>${item.calls}</td>
      <td><b>${Math.round(item.risk * 100)}%</b></td>
      <td><span class="badge ${badgeClass}">${badgeText}</span></td>
      <td><button class="btn btn-secondary" style="padding:0.3rem 0.6rem; font-size:0.8rem;" onclick="loadCustomerToPredictor('${item.id}')">Inspect</button></td>
    `;
    tbody.appendChild(tr);
  });
}

function filterTable() {
  const searchVal = document.getElementById('table-search').value.toLowerCase();
  const riskFilter = document.getElementById('table-filter-risk').value;
  const contractFilter = document.getElementById('table-filter-contract').value;

  const filtered = customerDataset.filter(item => {
    const matchesSearch = 
      item.contract.toLowerCase().includes(searchVal) ||
      item.internet.toLowerCase().includes(searchVal) ||
      item.id.toLowerCase().includes(searchVal);

    const matchesRisk = 
      riskFilter === 'all' ||
      (riskFilter === 'high' && item.risk >= 0.60) ||
      (riskFilter === 'low' && item.risk < 0.60);

    const matchesContract = 
      contractFilter === 'all' || item.contract === contractFilter;

    return matchesSearch && matchesRisk && matchesContract;
  });

  renderCustomerTable(filtered);
}

function loadCustomerToPredictor(custId) {
  const item = customerDataset.find(c => c.id === custId);
  if (!item) return;

  document.getElementById('input-age').value = item.age;
  document.getElementById('input-tenure').value = item.tenure;
  document.getElementById('val-tenure').innerText = item.tenure;

  document.getElementById('input-monthly').value = item.monthly;
  document.getElementById('val-monthly').innerText = '$' + item.monthly.toFixed(2);

  document.getElementById('input-calls').value = item.calls;
  document.getElementById('input-contract').value = item.contract;

  calculateChurnRisk();
  scrollToSection('predictor');
}

// Modal Dialog Handlers
function openAddModal() {
  document.getElementById('add-modal').classList.add('active');
}

function closeAddModal() {
  document.getElementById('add-modal').classList.remove('active');
}

function handleAddCustomer(e) {
  e.preventDefault();
  const age = parseInt(document.getElementById('m-age').value);
  const tenure = parseInt(document.getElementById('m-tenure').value);
  const monthly = parseFloat(document.getElementById('m-monthly').value);
  const calls = parseInt(document.getElementById('m-calls').value);
  const contract = document.getElementById('m-contract').value;

  // Calculate score
  let logOdds = -0.8 + 0.03 * (age - 40) - 0.05 * tenure + 0.015 * (monthly - 60) + 0.35 * calls;
  if (contract === 'Month-to-month') logOdds += 0.9;
  else if (contract === 'Two year') logOdds -= 1.1;

  const risk = 1 / (1 + Math.exp(-logOdds));

  const newCust = {
    id: `CUST-${1000 + customerDataset.length + 1}`,
    age, tenure, monthly, calls, contract,
    internet: "Fiber optic",
    risk,
    status: risk >= 0.60 ? "High Risk" : "Low Risk"
  };

  customerDataset.unshift(newCust);
  renderCustomerTable(customerDataset);
  closeAddModal();
}

function resetForm() {
  document.getElementById('churn-form').reset();
  document.getElementById('val-tenure').innerText = '14';
  document.getElementById('val-monthly').innerText = '$75.00';
  calculateChurnRisk();
}

function scrollToSection(id) {
  document.getElementById(id).scrollIntoView({ behavior: 'smooth' });
}
