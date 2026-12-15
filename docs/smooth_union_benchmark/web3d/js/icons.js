const paths = {
    volume:'M12 2 3 7v10l9 5 9-5V7L12 2ZM3 7l9 5 9-5M12 12v10M3 12l9 5 9-5M7.5 4.5l9 5v10M16.5 4.5l-9 5v10',
    vectors:'M3 13 12 4M6 4h6v6M10 20 20 10M14 10h6v6',
    cube:'M12 2 2.8 7.2v9.6L12 22l9.2-5.2V7.2L12 2ZM3 7.2l9 5 9-5M12 12.2V22',
    slice:'M3 9V4l9-2 9 2v5M3 15v5l9 2 9-2v-5M1 12l11-4 11 4-11 4L1 12Z',
    target:'M21 12a9 9 0 1 1-18 0 9 9 0 1 1 18 0M12 1v5m0 12v5M1 12h5m12 0h5M14 12a2 2 0 1 1-4 0 2 2 0 1 1 4 0',
    help:'M22 12a10 10 0 1 1-20 0 10 10 0 1 1 20 0M9 9a3 3 0 1 1 5 2.3c-1 .7-2 1.2-2 2.7m0 3v.2',
    full:'M3 9V3h6m6 0h6v6m0 6v6h-6M9 21H3v-6',
    down:'m6 9 6 6 6-6',
    route:'M9 6h8a3 3 0 0 1 0 6H7a3 3 0 0 0 0 6h8M8 6a2.5 2.5 0 1 1-5 0 2.5 2.5 0 1 1 5 0M21 18a2.5 2.5 0 1 1-5 0 2.5 2.5 0 1 1 5 0',
    height:'M12 2v20m-4-4 4 4 4-4M8 6l4-4 4 4M3 3h2M3 21h2',
    top:'M3 6h18v14H3zM7 11h3v4H7zM14 11h3m-3 4h3M9 3h6',
    side:'M3 4v16h18M6 16l5-7 3 4 4-7 3 5',
    reset:'M3 11a9 9 0 1 1 2 7M3 4v7h7',
    plus:'M12 4v16M4 12h16',minus:'M4 12h16',close:'M5 5l14 14M5 19 19 5',
    chart:'M4 20v-7m7 7V4m7 16V9',
    layers:'M2 7l10-5 10 5-10 5L2 7Zm0 5 10 5 10-5M2 17l10 5 10-5',
    shield:'M12 2 4 5v6c0 5 3 8 8 11 5-3 8-6 8-11V5L12 2ZM8.5 12l2.5 2.5 5-5',
    locate:'M3 10 21 3l-7 18-3-8-8-3Z',
    saddle:'M2 6c6 0 6 12 10 12s5-12 10-12M2 18c6 0 6-12 10-12s5 12 10 12',
    play:'M6 3v18l15-9L6 3Z',
    curve:'M2 16C8-12 16 36 22 8',
    rings:'M9 12a3 8 0 1 1-6 0 3 8 0 1 1 6 0M11 4a3 8 0 0 1 0 16M17 4a3 8 0 0 1 0 16M3 12h17',
    cloud:'M5 6h.5m5 0h.5m5 0h.5M7 12h.5m5 0h.5m5 0h.5M5 18h.5m5 0h.5m5 0h.5',
    arrow:'M4 20 20 4M9 4h11v11',tube:'M3 17C8-4 16 25 21 5M3 11C8-7 16 18 21 3M3 17C2 15 2 13 3 11M21 5V3'
};
export function icon(name) {
    return '<svg viewBox="0 0 24 24" fill="none" aria-hidden="true" stroke="currentColor" stroke-width="'+(name==='cloud'?3:1.8)+'" stroke-linecap="round" stroke-linejoin="round"><path d="'+paths[name]+'"/></svg>';
}
export function installIcons() {
    document.querySelectorAll('[data-icon]').forEach(i => i.outerHTML=icon(i.dataset.icon));
}
