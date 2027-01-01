const $ = id => document.getElementById(id);
const token = new URLSearchParams(location.search).get('token') || '';
const api = path => `${path}?token=${encodeURIComponent(token)}`;
let cases = {};
let uploadData = null;
let uploadName = '';
let uploadSize = null;
let question = '';
let roi = null;
let previewKey = null;
let requestVersion = 0;
let busy = false;
let zoomScale = 1;
const showcases = [
  {id: '34803', label: 'Biển Nhật · thiếu JR', expected: 'JR HIGHWAY BUS'},
  {id: '34841', label: 'Chữ trên tay · Russia', expected: 'Russia'},
  {id: '34891', label: 'Dãy số · thiếu 9, 0', expected: '1234567890'},
  {id: '37680', label: 'Chữ đỏ · Stiegl', expected: 'Stiegl'},
  {id: '37825', label: 'Số 10 → 11', expected: '11'},
  {id: '39251', label: 'Biển hiệu · Fresh', expected: 'Fresh'},
];

function status(message, error = false) {
  $('status').textContent = error ? '' : message;
  $('error').textContent = error ? message : '';
}

async function post(path, payload) {
  const response = await fetch(api(path), {
    method: 'POST',
    headers: {'Content-Type': 'application/json'},
    body: JSON.stringify(payload),
  });
  const data = await response.json();
  if (!response.ok) throw new Error(data.error || `HTTP ${response.status}`);
  return data;
}

function currentKey() {
  return uploadData ? `upload:${uploadName}:${uploadData.length}:${$('question').value.trim()}` : `case:${$('case').value}`;
}

function payload(includeBox = true) {
  if (!uploadData) return {question_id: $('case').value};
  const value = {image_b64: uploadData.split(',')[1], question: $('question').value.trim()};
  if (includeBox && roi) {
    value.box = roi.box;
    value.roi_fallback = roi.fallback;
    value.roi_source = roi.source;
    value.grounding_raw = roi.raw;
  }
  return value;
}

function clearResults() {
  $('results').hidden = true;
  $('answers').replaceChildren();
  $('benchResult').textContent = '';
}

function clearViews() {
  $('variants').replaceChildren();
  clearResults();
  previewKey = null;
}

function renderViews(data) {
  const labels = {clean: 'CLEAN · ảnh gốc', blur: 'Blur · Gaussian r=2', lr4: 'LR4 · bicubic ×4'};
  $('variants').innerHTML = ['clean', 'blur', 'lr4'].map(name => `
    <div class="variant ${$('condition').value === name ? 'selected' : ''}" id="v-${name}">
      <h3>${labels[name]}</h3>
      <img src="${data.views[name].image}" alt="Ảnh ${labels[name]}">
      <small>ROI được cắt từ ảnh này</small>
      <img class="crop" src="${data.views[name].crop}" alt="Crop ${labels[name]}">
    </div>`).join('');
  $('hint').textContent = uploadData
    ? `Ảnh đang xem: ${uploadName}. ROI Qwen trên ảnh Blur: [${data.box.join(', ')}]${data.fallback ? ' · fallback toàn ảnh' : ''}. Có thể sửa ROI bằng tay.`
    : `Ví dụ Q${data.question_id}, image_id ${data.image_id}. ROI đã lưu: [${data.box.join(', ')}].`;
}

function applyZoom() {
  const image = $('zoomImage');
  image.style.width = `${Math.round(image.naturalWidth * zoomScale)}px`;
  $('zoomLevel').textContent = `${Math.round(zoomScale * 100)}%`;
}

function fitZoom(isCrop = false) {
  const image = $('zoomImage');
  const viewport = $('zoomViewport');
  const fit = Math.min((viewport.clientWidth - 30) / image.naturalWidth,
                       (viewport.clientHeight - 30) / image.naturalHeight);
  zoomScale = isCrop ? Math.max(1, Math.min(4, fit)) : Math.min(1, fit);
  applyZoom();
}

function openZoom(image) {
  const dialog = $('zoomDialog');
  const enlarged = $('zoomImage');
  const isCrop = image.classList.contains('crop');
  $('zoomTitle').textContent = `${image.closest('.variant').querySelector('h3').textContent} · ${isCrop ? 'crop ROI' : 'toàn ảnh'}`;
  enlarged.onload = () => fitZoom(isCrop);
  enlarged.src = image.src;
  dialog.showModal();
  if (enlarged.complete && enlarged.naturalWidth) fitZoom(isCrop);
}

async function showPreview() {
  if (busy) return false;
  if (uploadData && !$('question').value.trim()) {
    status('Nhập câu hỏi để Qwen tìm ROI cho ảnh mới.', true);
    return false;
  }
  const key = currentKey();
  const version = ++requestVersion;
  busy = true;
  $('preview').disabled = true;
  $('run').disabled = true;
  status(uploadData ? `Qwen đang tìm ROI cho ${uploadName}...` : 'Đang tạo ảnh CLEAN, Blur và LR4...');
  try {
    const data = await post('/api/preview', payload());
    if (version !== requestVersion || key !== currentKey()) return false;
    roi = uploadData ? {
      box: data.box, fallback: data.fallback, source: data.roi_source,
      raw: data.grounding_raw,
    } : null;
    renderViews(data);
    previewKey = key;
    clearResults();
    status(`Đang hiển thị ${uploadData ? uploadName : `Q${data.question_id}`} · ROI [${data.box.join(', ')}].`);
    return true;
  } catch (error) {
    status(error.message, true);
    return false;
  } finally {
    busy = false;
    $('preview').disabled = false;
    $('run').disabled = false;
  }
}

async function run() {
  if (busy) return;
  if (previewKey !== currentKey()) {
    const okay = await showPreview();
    if (!okay) return;
  }
  busy = true;
  $('run').disabled = true;
  $('preview').disabled = true;
  status(`Đang chạy Qwen trên ${uploadData ? uploadName : `Q${$('case').value}`}...`);
  try {
    const data = await post('/api/run', {...payload(), condition: $('condition').value});
    const names = {
      raw_global_crop: 'Qwen gốc · toàn ảnh + crop',
      restored_global_crop_raw: 'S1b · phục hồi toàn ảnh',
      global_raw_crop_danh: 'Danh · phục hồi crop',
      restored_global_crop_danh: 'Kết hợp S1b + Danh',
    };
    $('answers').innerHTML = data.rows.map(row => `
      <div class="answer"><div class="tag">${names[row.arm]}</div><b></b>
      <span class="meta">${row.output_tokens} output token</span></div>`).join('');
    data.rows.forEach((row, index) => {
      $('answers').children[index].querySelector('b').textContent = row.answer || '(rỗng)';
    });
    $('measurement').textContent = `Ảnh: ${uploadData ? uploadName : `Q${data.question_id}`} · visual tokens ${data.visual_tokens} (${data.view_tokens.join(' + ')}) · tạo cả ${data.rows.length} kết quả tuần tự: ${data.total_s}s · ROI [${data.box.join(', ')}]. Bấm “Đo lại thời gian sinh” để xem số đo sau warm-up; không dùng lượt đơn để so tốc độ.`;
    const showcase = !uploadData && showcases.find(item => item.id === String(data.question_id));
    $('references').textContent = data.answers?.length
      ? `${showcase ? `Đáp án tham chiếu chính: ${showcase.expected}. ` : ''}10 đáp án TextVQA: ${data.answers.join(' · ')}`
      : 'Ảnh tải lên: không có đáp án tham chiếu.';
    $('repro').textContent = JSON.stringify({
      condition: data.condition, question_id: data.question_id, image_id: data.image_id,
      roi_source: data.roi_source, grounding_raw: data.grounding_raw,
      checkpoint_sha256: data.checkpoint_sha256, precision: data.precision,
      protocol: data.protocol, timing_scope: data.timing_scope,
    }, null, 2);
    $('results').hidden = false;
    $('benchResult').textContent = '';
    status(`Đã chạy xong trên ${uploadData ? uploadName : `Q${data.question_id}`}.`);
  } catch (error) {
    status(error.message, true);
  } finally {
    busy = false;
    $('run').disabled = false;
    $('preview').disabled = false;
  }
}

function showUploadImmediately(dataUrl) {
  $('variants').innerHTML = `<div class="variant"><h3>CLEAN · ${uploadName}</h3><img src="${dataUrl}" alt="Ảnh vừa tải lên"><small>Nhập câu hỏi để Qwen tự tìm ROI và tạo Blur, LR4, crop.</small></div>`;
}

function setupManualCanvas(dataUrl) {
  const image = new Image();
  image.onload = () => {
    uploadSize = [image.width, image.height];
    const canvas = $('draw');
    canvas.width = Math.min(900, image.width);
    canvas.height = Math.round(image.height * canvas.width / image.width);
    canvas.getContext('2d').drawImage(image, 0, 0, canvas.width, canvas.height);
  };
  image.src = dataUrl;
}

async function onUpload() {
  const file = $('upload').files[0];
  if (!file) return;
  if (file.size > 12_000_000) return status('Ảnh quá 12 MB.', true);
  const version = ++requestVersion;
  uploadName = file.name;
  uploadData = null;
  roi = null;
  clearViews();
  $('question').readOnly = false;
  $('question').value = '';
  $('manual').hidden = true;
  $('hint').textContent = `Đã chọn ${file.name}. Đang đọc ảnh...`;
  const reader = new FileReader();
  reader.onload = () => {
    if (version !== requestVersion) return;
    uploadData = reader.result;
    showUploadImmediately(uploadData);
    setupManualCanvas(uploadData);
    $('hint').textContent = `Ảnh đang xem: ${uploadName}. Nhập câu hỏi rồi Qwen sẽ tự tìm ROI trên ảnh Blur.`;
    status(`Đã tải ${uploadName}. Nhập câu hỏi và bấm “Qwen tìm ROI” hoặc “Chạy so sánh”.`);
  };
  reader.onerror = () => status('Không đọc được ảnh tải lên.', true);
  reader.readAsDataURL(file);
}

function useCase() {
  ++requestVersion;
  uploadData = null;
  uploadName = '';
  roi = null;
  $('upload').value = '';
  $('manual').hidden = true;
  $('question').readOnly = true;
  $('question').value = cases[$('case').value]?.question || '';
  clearViews();
  return showPreview();
}

function setupCanvasDrag() {
  const canvas = $('draw');
  let start = null;
  canvas.onpointerdown = event => {
    start = [event.offsetX, event.offsetY];
    canvas.setPointerCapture(event.pointerId);
  };
  canvas.onpointerup = event => {
    if (!start || !uploadSize) return;
    const values = [Math.min(start[0], event.offsetX), Math.min(start[1], event.offsetY),
                    Math.max(start[0], event.offsetX), Math.max(start[1], event.offsetY)];
    start = null;
    const box = values.map((value, i) => Math.round(value * uploadSize[i % 2] / (i % 2 ? canvas.height : canvas.width)));
    if (box[2] <= box[0] || box[3] <= box[1]) return status('ROI cần có chiều rộng và chiều cao.', true);
    roi = {box, fallback: false, source: 'manual_override', raw: null};
    clearViews();
    showPreview();
  };
}

async function init() {
  $('benchmark').onclick = async () => {
    if (busy || previewKey !== currentKey()) return;
    busy = true;
    $('benchmark').disabled = true;
    $('benchResult').textContent = 'Đang warm-up và đo 4 lượt, đảo thứ tự các nhánh...';
    try {
      const data = await post('/api/benchmark', {...payload(), condition: $('condition').value});
      const labels = {raw_global_crop: 'Qwen gốc', restored_global_crop_raw: 'S1b toàn ảnh',
                      global_raw_crop_danh: 'Danh crop', restored_global_crop_danh: 'Kết hợp'};
      $('benchResult').textContent = 'Trung vị thời gian sinh, bỏ 1 lượt warm-up, đảo thứ tự: ' +
        Object.entries(data.arms).map(([name, value]) => `${labels[name]} ${value.median_generation_s}s (${value.output_tokens.join('/')} output token)`).join(' · ') +
        '. Chỉ đo sinh đáp án, chưa gồm encoder ảnh/grounding.';
    } catch (error) {
      $('benchResult').textContent = `Đo lại thất bại: ${error.message}`;
    } finally {
      busy = false;
      $('benchmark').disabled = false;
    }
  };
  $('variants').onclick = event => {
    const image = event.target.closest('.variant img');
    if (image) openZoom(image);
  };
  $('zoomClose').onclick = () => $('zoomDialog').close();
  $('zoomIn').onclick = () => {zoomScale = Math.min(8, zoomScale * 1.5); applyZoom();};
  $('zoomOut').onclick = () => {zoomScale = Math.max(0.25, zoomScale / 1.5); applyZoom();};
  $('zoomFit').onclick = () => fitZoom($('zoomTitle').textContent.includes('crop ROI'));
  $('showcases').innerHTML = showcases.map(item => `<button class="secondary" data-qid="${item.id}" title="Đáp án tham chiếu: ${item.expected}">${item.label}</button>`).join('');
  $('showcases').onclick = async event => {
    const button = event.target.closest('button[data-qid]');
    if (!button) return;
    $('case').value = button.dataset.qid;
    $('condition').value = 'blur';
    if (await useCase()) await run();
  };
  $('preview').onclick = showPreview;
  $('run').onclick = run;
  $('upload').onchange = onUpload;
  $('case').onchange = useCase;
  $('question').oninput = () => {if (uploadData) {roi = null; clearViews(); showUploadImmediately(uploadData);}};
  $('condition').onchange = () => {
    document.querySelectorAll('.variant').forEach(card => card.classList.toggle('selected', card.id === `v-${$('condition').value}`));
    clearResults();
  };
  $('manualToggle').onclick = () => {
    if (!uploadData) return status('Hãy tải ảnh riêng trước.', true);
    $('manual').hidden = !$('manual').hidden;
  };
  setupCanvasDrag();
  try {
    const response = await fetch(api('/api/cases'));
    if (!response.ok) throw new Error(`Không nạp được ví dụ: HTTP ${response.status}`);
    const data = await response.json();
    cases = Object.fromEntries(data.cases.map(item => [String(item.question_id), item]));
    $('case').innerHTML = data.cases.map(item => `<option value="${item.question_id}">Q${item.question_id} · ${item.question.replaceAll('<', '&lt;').slice(0, 80)}</option>`).join('');
    if (cases['34803']) $('case').value = '34803';
    useCase();
  } catch (error) {
    status(error.message, true);
  }
}

init();
