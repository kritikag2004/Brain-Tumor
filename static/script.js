document.addEventListener("DOMContentLoaded", () => {
    const dropZone = document.getElementById('drop-zone');
    const fileInput = document.getElementById('file-input');
    const browseBtn = document.getElementById('browse-btn');
    const previewImg = document.getElementById('preview-image');
    const uploadContent = document.querySelector('.upload-content');
    const predictBtn = document.getElementById('predict-btn');
    
    const resultsPanel = document.getElementById('results-panel');
    const loadingSpinner = document.getElementById('loading-spinner');
    const resultContent = document.getElementById('result-content');
    
    let selectedFile = null;

    // Drag and Drop Handles
    dropZone.addEventListener('dragover', (e) => {
        e.preventDefault();
        dropZone.classList.add('dragover');
    });

    dropZone.addEventListener('dragleave', () => dropZone.classList.remove('dragover'));

    dropZone.addEventListener('drop', (e) => {
        e.preventDefault();
        dropZone.classList.remove('dragover');
        if (e.dataTransfer.files.length) {
            handleFile(e.dataTransfer.files[0]);
        }
    });

    browseBtn.addEventListener('click', () => fileInput.click());
    
    fileInput.addEventListener('change', (e) => {
        if (e.target.files.length) {
            handleFile(e.target.files[0]);
        }
    });

    function handleFile(file) {
        if (!file.type.startsWith('image/')) {
            alert("Please upload an image file (e.g. .jpg, .png)");
            return;
        }
        selectedFile = file;
        const reader = new FileReader();
        reader.onload = (e) => {
            previewImg.src = e.target.result;
            previewImg.style.display = 'block';
            uploadContent.style.display = 'none';
            predictBtn.disabled = false;
            
            // reset panels
            resultsPanel.style.display = 'none';
        }
        reader.readAsDataURL(file);
    }

    // Prediction Logic
    predictBtn.addEventListener('click', async () => {
        if (!selectedFile) return;

        // UI States
        predictBtn.disabled = true;
        resultsPanel.style.display = 'block';
        loadingSpinner.style.display = 'block';
        resultContent.style.display = 'none';
        
        // Reset old visual classes
        const predText = document.getElementById('prediction-text');
        const confFill = document.getElementById('confidence-fill');
        predText.className = '';
        confFill.className = 'confidence-fill';
        confFill.style.width = '0%';

        // Prep Data
        const formData = new FormData();
        formData.append('file', selectedFile);

        try {
            const response = await fetch('/predict', {
                method: 'POST',
                body: formData
            });
            const data = await response.json();

            if (data.error) {
                alert("Error: " + data.error);
                resultsPanel.style.display = 'none';
                predictBtn.disabled = false;
                return;
            }

            // Display Results
            loadingSpinner.style.display = 'none';
            resultContent.style.display = 'block';

            predText.innerText = data.prediction;
            document.getElementById('confidence-val').innerText = data.confidence;
            
            if (data.is_tumor) {
                predText.classList.add('tumor-positive');
                confFill.classList.add('tumor-positive-bar');
            } else {
                predText.classList.add('healthy-negative');
                confFill.classList.add('healthy-negative-bar');
            }

            // Animate bar
            setTimeout(() => {
                confFill.style.width = data.confidence;
            }, 100);
            
            predictBtn.disabled = false;

        } catch (err) {
            console.error(err);
            alert("Failed to communicate with the Neural Network backend.");
            resultsPanel.style.display = 'none';
            predictBtn.disabled = false;
        }
    });

    // --- Dynamic Scroll Animations (Intersection Observer) ---
    const observerOptions = {
        root: null,
        rootMargin: '0px',
        threshold: 0.15
    };

    const scrollObserver = new IntersectionObserver((entries, observer) => {
        entries.forEach(entry => {
            if (entry.isIntersecting) {
                entry.target.classList.add('active');
                // Optional: Stop observing once faded in
                // observer.unobserve(entry.target); 
            }
        });
    }, observerOptions);

    const revealElements = document.querySelectorAll('.reveal-scroll');
    revealElements.forEach(el => scrollObserver.observe(el));
});
