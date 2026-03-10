// backend/static/script.js
function uploadImage() {
    const fileInput = document.getElementById("imageInput");
    const file = fileInput.files[0];

    if (!file) {
        alert("Please select an image.");
        return;
    }

    const formData = new FormData();
    formData.append("image", file);

    fetch("/upload", {
        method: "POST",
        body: formData
    })
    .then(res => res.json())
    .then(data => {
        if (data.error) {
            document.getElementById("result").innerText = "Error: " + data.error;
        } else {
            document.getElementById("result").innerHTML = `
                <strong>Condition:</strong> ${data.predicted_condition}<br>
                <strong>Severity:</strong> ${data.severity}<br>
                <strong>Advice:</strong> ${data.advice}<br>
                <strong>See Doctor:</strong> ${data.see_doctor ? 'Yes' : 'No'}
            `;
        }
    })
    .catch(err => {
        document.getElementById("result").innerText = "Error uploading image.";
        console.error(err);
    });
}
