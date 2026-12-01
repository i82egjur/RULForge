// Keep Lumina's disclosure buttons and active-page behavior. Open the
// top-level sections after Alpine initializes the desktop and mobile trees.
document.addEventListener("alpine:initialized", () => {
    const roots = document.querySelectorAll(
        ".lumina-sidebar-nav > ul > li.toctree-l1.is-collapsed"
    );
    for (const root of roots) {
        const toggle = root.querySelector(":scope > .lumina-sidebar-nav-toggle");
        if (toggle) {
            toggle.click();
        }
    }
}, { once: true });
