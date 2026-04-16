// =======================
// LIVE CLOCK
// =======================

function updateClock() {

    const now = new Date()

    const time = now.toLocaleTimeString()

    const date = now.toDateString()

    document.getElementById("liveClock").innerHTML =
        `${time} · ${date}`
}

setInterval(updateClock, 1000)

updateClock()

// =======================
// REFRESH BUTTON
// =======================

document.getElementById("refreshBtn").addEventListener("click", () => {

    const btn = document.getElementById("refreshBtn")

    btn.innerHTML = `<i class="fas fa-spinner fa-spin"></i> Refreshing`

    setTimeout(() => {

        location.reload()

    }, 800)

})

// =======================
// EXPORT BUTTON
// =======================

document.getElementById("exportBtn").addEventListener("click", () => {

    alert("Exporting factory report...")

    const report =
`AI SMART FACTORY REPORT

Workers Present: 142
PPE Violations: 3
Machines Active: 11
Zone Alerts: 1
Risk Score: 62%
`

    const blob = new Blob([report], {type: "text/plain"})

    const a = document.createElement("a")

    a.href = URL.createObjectURL(blob)

    a.download = "factory_report.txt"

    a.click()

})

// =======================
// MODULE NAVIGATION
// =======================

document.getElementById("attendanceModule").onclick = () => {
    window.location.href = "attendance.html"
}

document.getElementById("ppeModule").onclick = () => {
    window.location.href = "ppe.html"
}

document.getElementById("zoneModule").onclick = () => {
    window.location.href = "zone.html"
}

document.getElementById("machineModule").onclick = () => {
    window.location.href = "machine.html"
}

document.getElementById("riskModule").onclick = () => {
    window.location.href = "risk.html"
}

// =======================
// SIDEBAR NAVIGATION
// =======================

document.getElementById("sbAttendance").onclick = () => {
    window.location.href = "attendance.html"
}

document.getElementById("sbPPE").onclick = () => {
    window.location.href = "ppe.html"
}

document.getElementById("sbZone").onclick = () => {
    window.location.href = "zone.html"
}

document.getElementById("sbMachines").onclick = () => {
    window.location.href = "machine.html"
}

document.getElementById("sbAnalytics").onclick = () => {
    window.location.href = "risk.html"
}

// =======================
// AI CHAT BUTTON
// =======================

document.querySelector(".ai-chat-widget").onclick = () => {

    alert("AI Supervisor assistant coming soon.")

}