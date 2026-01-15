document.addEventListener('DOMContentLoaded', () => {
    // Elements
    const video = document.getElementById('video');
    const startBtn = document.getElementById('start-camera');
    const stopBtn = document.getElementById('stop-camera');
    const captureBtn = document.getElementById('capture');
    const uploadArea = document.getElementById('upload-area');
    const fileInput = document.getElementById('file-input');
    const resultsArea = document.getElementById('emotion-results');
    const placeholder = document.getElementById('placeholder-text');

    // Tab Switching
    document.querySelectorAll('.tab-btn').forEach(btn => {
        btn.addEventListener('click', () => {
            document.querySelectorAll('.tab-btn, .tab-panel').forEach(el => el.classList.remove('active'));
            btn.classList.add('active');
            document.getElementById(`${btn.dataset.tab}-tab`).classList.add('active');
        });
    });

    // Camera Logic
    let stream = null;

    startBtn.onclick = async () => {
        try {
            stream = await navigator.mediaDevices.getUserMedia({ video: true });
            video.srcObject = stream;
            startBtn.disabled = true;
            stopBtn.disabled = false;
            captureBtn.disabled = false;
        } catch (err) {
            alert("Camera access denied or not available");
        }
    };

    stopBtn.onclick = () => {
        if (stream) {
            stream.getTracks().forEach(track => track.stop());
            video.srcObject = null;
            startBtn.disabled = false;
            stopBtn.disabled = true;
            captureBtn.disabled = true;
        }
    };

    // Simulated Analysis
    captureBtn.onclick = () => {
        showLoading();
        setTimeout(simulateResults, 1500);
    };

    function showLoading() {
        placeholder.style.display = 'none';
        resultsArea.style.display = 'none';
        document.getElementById('loading').style.display = 'block';
    }

    function simulateResults() {
        document.getElementById('loading').style.display = 'none';
        resultsArea.style.display = 'block';
        
        const emotions = [
            { name: 'Happy', score: 82 },
            { name: 'Surprised', score: 12 },
            { name: 'Neutral', score: 6 }
        ];

        const container = document.getElementById('all-emotions');
        container.innerHTML = emotions.map(e => `
            <div class="stat-row">
                <div class="stat-info">
                    <span>${e.name}</span>
                    <span>${e.score}%</span>
                </div>
                <div class="stat-bar-bg">
                    <div class="stat-bar-fill" style="width: ${e.score}%"></div>
                </div>
            </div>
        `).join('');

        document.getElementById('primary-emotion-name').innerText = emotions[0].name;
        document.getElementById('primary-emotion-confidence').innerText = emotions[0].score + '%';
    }

    // Upload Logic
    uploadArea.onclick = () => fileInput.click();
    fileInput.onchange = (e) => {
        const file = e.target.files[0];
        if (file) {
            const reader = new FileReader();
            reader.onload = (event) => {
                document.getElementById('preview-image').src = event.target.result;
                uploadArea.style.display = 'none';
                document.getElementById('uploaded-image').style.display = 'block';
            };
            reader.readAsDataURL(file);
        }
    };
});