import html
import io
import json
import numpy as np
import pandas as pd
import streamlit as st
from core import FraudDetector, ROOT, MODEL_DIR

from pathlib import Path as _P
st.set_page_config(page_title="Sentinel · Fraud Detection", page_icon=str(_P(__file__).parent / "sentinel_favicon.png"), layout="wide")

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Poppins:wght@400;500;600;700&family=Space+Grotesk:wght@500;600;700&display=swap');
html{color-scheme:dark}
.stApp,.stApp p,.stApp h1,.stApp h2,.stApp h3,.stApp label,.stApp button,.stApp input{font-family:'Poppins','Segoe UI',sans-serif}
.stApp h1,.stApp h2,.stApp h3,.ctitle,.gs-bn,.v,h3,.wprice{font-family:'Space Grotesk','Poppins',sans-serif!important;font-weight:700!important;letter-spacing:-.015em}
.gs-bn{font-size:1.1rem!important;text-transform:uppercase;letter-spacing:.14em!important}.stApp h1,.stApp h2{text-transform:none}
.stApp h3{font-size:1.15rem!important;letter-spacing:-.02em!important}
.stApp{background:radial-gradient(240px 240px at 70px 16%,rgba(59,130,246,.30),transparent 70%),radial-gradient(300px 300px at 250px 60%,rgba(96,165,250,.26),transparent 70%),radial-gradient(900px 520px at 78% -5%,rgba(37,99,235,.30),transparent 60%),radial-gradient(700px 500px at 0% 100%,rgba(30,58,138,.32),transparent 60%),#030712;background-attachment:fixed}
.stApp,.stApp p,.stApp label,.stApp li,.stApp div{color:#f3eef6}
header[data-testid="stHeader"]{background:transparent}
.block-container{max-width:1300px;margin:1rem auto;padding:1.8rem 2rem 2.2rem 2rem!important;border-radius:32px;
 background:linear-gradient(160deg,rgba(148,163,184,.40),rgba(51,65,85,.56) 42%,rgba(15,23,42,.78));
 border:1px solid rgba(255,255,255,.10);box-shadow:0 30px 80px rgba(0,0,0,0.60)}
/* ===== Glass theme: top navbar (all pages) ===== */
section[data-testid="stSidebar"],[data-testid="stSidebarCollapseButton"],[data-testid="collapsedControl"]{display:none!important}
.st-key-topbar{position:sticky;top:.5rem;z-index:50;margin:0 0 1.2rem 0;padding:8px 14px;border-radius:999px;box-sizing:border-box;
 background:linear-gradient(165deg,rgba(255,255,255,.17),rgba(255,255,255,.055) 36%,rgba(255,255,255,.035) 66%,rgba(191,219,254,.12));
 -webkit-backdrop-filter:blur(26px) saturate(150%);backdrop-filter:blur(26px) saturate(150%);
 border:1px solid rgba(255,255,255,.22);
 box-shadow:inset 0 1px 0 rgba(0,0,0,0.75),inset 0 -20px 40px rgba(96,165,250,.10),0 18px 50px rgba(0,0,0,0.55)}
.st-key-topbar [data-testid="stHorizontalBlock"]{align-items:center;gap:.6rem}
.gs-brand{display:flex;align-items:center;gap:10px;padding-left:6px}
[data-testid="stAppDeployButton"],.stDeployButton,[data-testid="stToolbar"] [data-testid="stAppDeployButton"]{display:none!important}
.gs-logo{width:40px;height:40px;border-radius:50%;flex:none;display:flex;align-items:center;justify-content:center;background:linear-gradient(145deg,#dbeafe,#2563eb 72%);box-shadow:0 6px 18px rgba(96,165,250,.45),inset 0 1px 0 rgba(0,0,0,1.25)}
.gs-bn{font-size:1rem;font-weight:700;color:#f3eef6;line-height:1.15}
.gs-bs{font-size:.68rem;color:rgba(8,14,28,.58)}
.st-key-nav [data-testid="stRadioGroup"]{display:flex;flex-direction:row;flex-wrap:wrap;justify-content:center;align-items:center;gap:.3rem}
.st-key-nav [data-testid="stRadioGroup"]>div{width:auto}
.st-key-nav label[data-testid="stRadioOption"]{position:relative;margin:0;padding:8px 16px;border-radius:999px;background:transparent;border:1px solid transparent;cursor:pointer}
.st-key-nav label[data-testid="stRadioOption"]>div>div:first-child{display:none}
.st-key-nav label[data-testid="stRadioOption"] p{margin:0;white-space:nowrap;font-size:.9rem;font-weight:500;color:rgba(243,238,246,.72)!important}
.st-key-nav label[data-testid="stRadioOption"]:hover{background:rgba(255,255,255,.08)}
.st-key-nav label[data-testid="stRadioOption"][data-selected="true"]{background:linear-gradient(180deg,rgba(255,255,255,.23),rgba(255,255,255,.08));border-color:rgba(255,255,255,.40);box-shadow:inset 0 1px 0 rgba(0,0,0,1.05),0 8px 22px rgba(0,0,0,0.27);-webkit-backdrop-filter:blur(10px);backdrop-filter:blur(10px)}
.st-key-nav label[data-testid="stRadioOption"][data-selected="true"] p{color:#f3eef6!important;font-weight:600}
.st-key-nav label[data-testid="stRadioOption"]::after{position:absolute;top:-6px;right:-6px}
.st-key-tb_tune button,.st-key-tb_user button{border-radius:999px!important;background:rgba(255,255,255,.08)!important;border:1px solid rgba(255,255,255,.18)!important;color:#f3eef6!important;box-shadow:none!important;font-size:.85rem;min-height:40px}
.st-key-tb_tune button:hover,.st-key-tb_user button:hover{background:rgba(255,255,255,.16)!important;transform:none;filter:none}
.st-key-tb_user button{width:40px;min-width:40px;height:40px;padding:0;border-radius:50%!important;font-weight:700;background:linear-gradient(135deg,#dbeafe,#1d4ed8)!important;color:#0b1220!important;border:none!important}
div[data-testid="stPopoverBody"],div[data-baseweb="popover"]>div{background:rgba(8,14,28,.82)!important;-webkit-backdrop-filter:blur(22px);backdrop-filter:blur(22px);border:1px solid rgba(255,255,255,.18)!important;border-radius:22px!important;box-shadow:0 20px 50px rgba(0,0,0,0.55)}
.st-key-usercard{border-top:1px solid rgba(255,255,255,.12);padding-top:14px}
.st-key-usercard{border-top:1px solid rgba(255,255,255,.12);padding-top:14px}
.gs-user{display:flex;align-items:center;gap:12px;margin-bottom:.55rem}
.gs-av{position:relative;width:42px;height:42px;border-radius:50%;flex:none;display:flex;align-items:center;justify-content:center;font-weight:700;color:#0b1220;background:linear-gradient(135deg,#dbeafe,#1d4ed8);box-shadow:inset 0 1px 0 rgba(0,0,0,1.25)}
.gs-av i{position:absolute;right:-1px;bottom:-1px;width:12px;height:12px;border-radius:50%;background:#4ade80;border:2px solid #1e293b}
.gs-un{font-weight:600;font-size:.92rem;color:#f3eef6;line-height:1.2}
.gs-us{font-size:.72rem;color:rgba(8,14,28,.58);max-width:170px;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
.st-key-usercard .stButton>button{border-radius:999px;background:rgba(255,255,255,.08)!important;border:1px solid rgba(255,255,255,.18)!important;color:#f3eef6!important;font-size:.82rem;padding:.35rem .8rem;box-shadow:none!important}
.st-key-usercard .stButton>button:hover{background:rgba(255,255,255,.16)!important;transform:none;filter:none}
.hdr{display:flex;justify-content:space-between;align-items:center;margin-bottom:1.4rem}
.welcome{font-size:2rem;font-weight:600;color:#f3eef6;line-height:1.2}
.welcome .name{color:#93c5fd}
.wsub2{font-size:.85rem;color:rgba(243,238,246,.65)}
.hright{display:flex;align-items:center;gap:12px}
.status{display:flex;align-items:center;gap:8px;background:rgba(8,14,28,.62);border-radius:999px;padding:10px 18px;font-size:.85rem}
.status i{width:9px;height:9px;border-radius:50%;background:#4ade80;box-shadow:0 0 10px #4ade80}
.avatar{width:46px;height:46px;border-radius:50%;display:flex;align-items:center;justify-content:center;font-weight:700;background:linear-gradient(135deg,#93c5fd,#2563eb);color:#0b1220}
[data-testid="stElementContainer"]:has(.card-marker),[data-testid="stElementContainer"]:has(.cta-marker){display:none}
[data-testid="stVerticalBlock"]:has(> [data-testid="stElementContainer"] .card-marker),[data-testid="stVerticalBlock"]:has(> [data-testid="stElementContainer"] .cta-marker){background:rgba(8,14,28,.62);border:1px solid rgba(255,255,255,.06)!important;border-radius:26px!important;padding:16px 18px!important}
[data-testid="stVerticalBlock"]:has(> [data-testid="stElementContainer"] .cta-marker){background:radial-gradient(ellipse 80% 50% at 50% 118%,rgba(96,165,250,.55),transparent 70%),rgba(8,14,28,.62)}
.card{background:rgba(8,14,28,.62);border:1px solid rgba(255,255,255,.06);border-radius:26px;padding:22px 24px;margin-bottom:1rem}
.card.topcard{height:378px;overflow:hidden;padding:18px 20px;margin:0}.stApp .topcard .wprice{line-height:1.2}.topcard .wrow{padding:9px 0}
.card.total{background:radial-gradient(circle at 18% 25%,rgba(96,165,250,.55),transparent 55%),rgba(8,14,28,.62)}
.hero-v{font-size:2.6rem;font-weight:700;color:#f3eef6;line-height:1.1;margin:.5rem 0 .3rem 0}
.chips{display:flex;gap:8px;flex-wrap:wrap;margin-top:.9rem}
.topcard .wico{background:linear-gradient(135deg,#dbeafe,#1d4ed8);color:#0b1220;font-weight:700}
.ctitle{font-size:1.1rem;font-weight:600;color:#f3eef6}
.ctitle.center,.csub{text-align:center}
.csub{font-size:.8rem;color:rgba(243,238,246,.6);margin:.3rem 0 1rem 0}
.crow{display:flex;justify-content:space-between;align-items:center}
.chip{border:1.5px solid rgba(8,14,28,.6);border-radius:999px;padding:4px 16px;font-size:.8rem}
.bignum{font-size:2.6rem;font-weight:700;margin:1.2rem 0 .2rem 0;color:#f3eef6}
.muted{font-size:.8rem;color:rgba(243,238,246,.6)}
.wrow{display:flex;align-items:center;gap:12px;padding:11px 0;border-top:1px solid rgba(255,255,255,.07)}
.wico{width:34px;height:34px;border-radius:50%;background:rgba(255,255,255,.1);display:flex;align-items:center;justify-content:center;font-size:.8rem;font-weight:600}
.wmid{flex:1}.wname{font-weight:600;font-size:.95rem}.wsub{font-size:.72rem;color:rgba(243,238,246,.55)}
.wright{text-align:right}.wprice{font-weight:600;font-size:.95rem}
.tiles{display:grid;grid-template-columns:1fr 1fr;gap:12px;margin-top:1rem}
.tiles.three{grid-template-columns:1fr 1fr 1fr}
.tile{background:rgba(255,255,255,.045);border:1px solid rgba(255,255,255,.06);border-radius:20px;padding:16px 18px}
.tv{font-size:1.45rem;font-weight:700;color:#f3eef6}.tl{font-size:.78rem;color:rgba(243,238,246,.7)}
.td{font-size:.72rem;margin-top:4px}.td.bad{color:#fda4af}.td.ok{color:#4ade80}
.badge{padding:2px 12px;border-radius:99px;font-weight:600;font-size:.7rem;display:inline-block}
.badge.bad{background:rgba(251,113,133,.18);color:#fda4af;border:1px solid rgba(251,113,133,.45)}
.badge.warn{background:rgba(251,191,36,.14);color:#fde68a;border:1px solid rgba(251,191,36,.45)}
.badge.ok{background:rgba(96,165,250,.14);color:#bfdbfe;border:1px solid rgba(96,165,250,.4)}
.result{padding:26px 28px;border-radius:26px;background:rgba(8,14,28,.62);border:1px solid rgba(255,255,255,.07)}
.result.bad{background:radial-gradient(circle at 20% 20%,rgba(251,113,133,.35),transparent 60%),rgba(8,14,28,.62)}
.result.ok{background:radial-gradient(circle at 20% 20%,rgba(96,165,250,.45),transparent 60%),rgba(8,14,28,.62)}
.result .big{font-size:3.2rem;font-weight:700;line-height:1.1;color:#f3eef6}
.result .bar{height:12px;border-radius:99px;background:rgba(255,255,255,.12);margin:.8rem 0 1rem 0;overflow:hidden}
.result .bar div{height:100%;border-radius:99px;background:linear-gradient(90deg,#60a5fa,#fb7185)}
.result .verdict{font-size:1.3rem;font-weight:700}
.table-wrap{overflow-x:auto;border-radius:18px;margin-top:.6rem}
table.dk{width:100%;border-collapse:collapse;font-size:.88rem}
table.dk th{position:sticky;top:0;background:#0c1422;text-align:right;padding:10px 14px;font-weight:600;color:#93c5fd}
table.dk td{text-align:right;padding:9px 14px;border-top:1px solid rgba(255,255,255,.07)}
.stApp table.dk th,.stApp table.dk td{border:none!important;border-bottom:1px solid rgba(191,219,254,.12)!important}
.stApp table.dk{margin:0}
table.dk tr:hover td{background:rgba(255,255,255,.04)}
[data-testid="stFileUploaderDropzone"]{background:rgba(255,255,255,.04);border:1.5px dashed rgba(96,165,250,.5);border-radius:18px}
[data-testid="stFileUploaderDropzone"] button,.stButton>button,.stDownloadButton>button,[data-testid="stFormSubmitButton"]>button{background:linear-gradient(135deg,#bfdbfe,#3b82f6)!important;color:#0b1220!important;border:none!important;border-radius:999px!important;font-weight:600;padding:.45rem 1.6rem;box-shadow:0 8px 24px rgba(96,165,250,.30)}
[data-testid="stFileUploaderDropzone"] *{color:#f3eef6}
div[data-baseweb="select"]>div,div[data-baseweb="input"],div[data-baseweb="base-input"],div[data-testid="stNumberInput"] input{background:rgba(255,255,255,.06)!important;border-color:rgba(255,255,255,.14)!important;color:#f3eef6!important;border-radius:14px!important}
div[data-testid="stNumberInput"] button{background:rgba(255,255,255,.08)!important;color:#f3eef6!important;box-shadow:none!important}
ul[role="listbox"]{background:#0c1422!important;border:1px solid rgba(191,219,254,.2)!important;border-radius:14px!important;max-height:200px!important}
div[data-baseweb="popover"]{z-index:999!important}
[data-testid="stSlider"] [role="slider"]{background:#bfdbfe!important;box-shadow:0 0 12px rgba(191,219,254,.8)}
div[data-testid="stCaptionContainer"] *{color:rgba(243,238,246,.7)!important}
div[data-testid="stExpander"]{background:rgba(8,14,28,.62);border:1px solid rgba(255,255,255,.06);border-radius:20px}
/* ===== Scrollbar matching the theme ===== */
/* Chrome 121+ ignores ::-webkit-scrollbar when scrollbar-color/width is set, so reset first */
*{scrollbar-width:auto!important;scrollbar-color:auto!important}
/* Custom accent: neutral track, soft rounded accent thumb */
*::-webkit-scrollbar{width:10px;height:10px;background:#0b1020}
*::-webkit-scrollbar-track{background:#0b1020}
*::-webkit-scrollbar-thumb{background:rgba(96,165,250,.55);border-radius:999px;border:2px solid #0b1020;min-height:48px}
*::-webkit-scrollbar-thumb:hover{background:rgba(96,165,250,.85)}
*::-webkit-scrollbar-thumb:active{background:#60a5fa}
*::-webkit-scrollbar-button{display:none;width:0;height:0}
*::-webkit-scrollbar-corner{background:#0b1020}
@supports not selector(::-webkit-scrollbar){*{scrollbar-width:thin!important;scrollbar-color:#60a5fa #0b1020!important}}
/* ===== Tab ===== */
[data-baseweb="tab-list"]{gap:.4rem;overflow-x:auto}
button[data-baseweb="tab"]{background:transparent;color:rgba(243,238,246,.65);padding:6px 14px}
button[data-baseweb="tab"][aria-selected="true"]{color:#f3eef6}
[data-baseweb="tab-highlight"]{background:linear-gradient(90deg,#bfdbfe,#3b82f6)!important;height:3px;border-radius:99px}
[data-baseweb="tab-border"]{background:rgba(255,255,255,.08)!important}
/* ===== Compact upload card (after data is loaded) ===== */
.st-key-upl_compact .csub,.st-key-upl_compact .ctitle{display:none}
.st-key-upl_compact [data-testid="stFileUploaderDropzone"]{padding:.6rem .8rem}
.st-key-upl_compact [data-testid="stFileUploaderDropzoneInstructions"] small{display:none}
/* ===== Desktop: fit one screen ===== */
@media (min-width:992px){
 .block-container{margin:.6rem auto;padding:1.1rem 1.6rem 1.2rem 1.6rem!important}
 .hdr{margin-bottom:.8rem}.welcome{font-size:1.6rem}
 .card{padding:14px 20px;margin-bottom:.7rem}
 .bignum{font-size:2.1rem;margin:.5rem 0 .1rem 0}
 .wrow{padding:7px 0}.wico{width:30px;height:30px}
 .tiles{gap:10px;margin-top:.6rem}.tile{padding:11px 14px}.tv{font-size:1.3rem}
  [data-testid="stVerticalBlock"]{gap:.7rem}
}
@media (min-width:992px) and (max-height:800px){
 .welcome{font-size:1.35rem}.wrow{padding:5px 0}.tile{padding:8px 12px}.tv{font-size:1.15rem}
 .bignum{font-size:1.8rem}.hdr{margin-bottom:.5rem}
}
/* ===== Phone / small screen ===== */
@media (max-width:991px){
 .block-container{max-width:100%;margin:.4rem;padding:1rem .85rem 1.2rem .85rem!important;border-radius:22px}
 [data-testid="stHorizontalBlock"]{gap:.7rem}
 [data-testid="stVerticalBlock"]{gap:.7rem}
 .hdr{flex-wrap:wrap;gap:.6rem;margin-bottom:.9rem}
 .welcome{font-size:1.3rem}.wsub2{font-size:.78rem}
 .status{padding:6px 12px;font-size:.72rem}.avatar{width:38px;height:38px}
 .card{padding:14px 16px;margin-bottom:.7rem;border-radius:20px}
 .bignum{font-size:2rem;margin:.6rem 0 .1rem 0}
 .tiles{gap:8px}.tile{padding:10px 12px;border-radius:16px}.tv{font-size:1.1rem}.tl{font-size:.72rem}
 .tiles.three{grid-template-columns:1fr 1fr 1fr}
 .result{padding:18px 20px}.result .big{font-size:2.4rem}
 table.dk{font-size:.76rem}table.dk th,table.dk td{padding:7px 9px}
    .st-key-upl_compact [data-testid="stFileUploaderDropzone"]{flex-wrap:wrap}
}
@media (max-width:991px){
 .st-key-topbar{top:.3rem;border-radius:26px}
 .st-key-nav [data-testid="stRadioGroup"]{flex-wrap:nowrap;justify-content:flex-start;overflow-x:auto}
 .gs-bs{display:none}
}
@media (max-width:480px){
 .tiles.three{grid-template-columns:1fr 1fr}
 .welcome{font-size:1.15rem}
 .status{display:none}
}
/* ===== Page transitions ===== */
@keyframes masuk0{from{opacity:0;transform:translateY(22px)}to{opacity:1;transform:none}}
@keyframes masuk1{from{opacity:0;transform:translateY(22px)}to{opacity:1;transform:none}}
@keyframes masuk2{from{opacity:0;transform:translateY(22px)}to{opacity:1;transform:none}}
.st-key-page0{animation:masuk0 .5s cubic-bezier(.22,1,.36,1) backwards}
.st-key-page1{animation:masuk1 .5s cubic-bezier(.22,1,.36,1) backwards}
.st-key-page2{animation:masuk2 .5s cubic-bezier(.22,1,.36,1) backwards}
.st-key-page3{animation:masuk0 .5s cubic-bezier(.22,1,.36,1) backwards}
.st-key-page4{animation:masuk1 .5s cubic-bezier(.22,1,.36,1) backwards}
/* hide old page content while the new page loads */
[class*="st-key-page"] [data-stale="true"]{opacity:.35;transition:opacity .2s}
.st-key-nav label[data-testid="stRadioOption"]{transition:background .25s,border-color .25s,box-shadow .25s,transform .25s}
.st-key-nav label[data-testid="stRadioOption"]:hover{transform:translateY(-1px)}
.stButton>button,.stDownloadButton>button,.tile,.wrow{transition:transform .2s,filter .2s,background .2s}
.stButton>button:hover,.tile:hover{transform:translateY(-2px);filter:brightness(1.08)}
[data-baseweb="tab-panel"],[role="tabpanel"]{animation:masuk0 .4s ease backwards}
@keyframes tblNext0{from{opacity:0;transform:translateX(16px)}to{opacity:1;transform:none}}
@keyframes tblNext1{from{opacity:0;transform:translateX(16px)}to{opacity:1;transform:none}}
@keyframes tblPrev0{from{opacity:0;transform:translateX(-16px)}to{opacity:1;transform:none}}
@keyframes tblPrev1{from{opacity:0;transform:translateX(-16px)}to{opacity:1;transform:none}}
.table-wrap.pg-next-0{animation:tblNext0 .32s cubic-bezier(.22,1,.36,1) backwards}
.table-wrap.pg-next-1{animation:tblNext1 .32s cubic-bezier(.22,1,.36,1) backwards}
.table-wrap.pg-prev-0{animation:tblPrev0 .32s cubic-bezier(.22,1,.36,1) backwards}
.table-wrap.pg-prev-1{animation:tblPrev1 .32s cubic-bezier(.22,1,.36,1) backwards}
/* ===== Unified glass for every card ===== */
.card,.result,[data-testid="stVerticalBlockBorderWrapper"],[data-testid="stVerticalBlock"]:has(> [data-testid="stElementContainer"] .card-marker),[data-testid="stVerticalBlock"]:has(> [data-testid="stElementContainer"] .cta-marker),div[data-testid="stExpander"]{
 background:linear-gradient(165deg,rgba(255,255,255,.17),rgba(255,255,255,.055) 36%,rgba(255,255,255,.035) 66%,rgba(191,219,254,.12)),rgba(8,14,28,.5)!important;
 -webkit-backdrop-filter:blur(22px) saturate(150%);backdrop-filter:blur(22px) saturate(150%);
 border:1px solid rgba(255,255,255,.2)!important;
 box-shadow:inset 0 1px 0 rgba(0,0,0,0.70),0 18px 50px rgba(0,0,0,0.40)}
[data-testid="stVerticalBlockBorderWrapper"] [data-testid="stVerticalBlock"]:has(> [data-testid="stElementContainer"] .card-marker){background:none!important;border:none!important;box-shadow:none!important;backdrop-filter:none!important}
.card.total{background:radial-gradient(circle at 18% 25%,rgba(96,165,250,.5),transparent 55%),rgba(10,16,30,.5)!important}
/* ===== Navbar: one row, no wrapping ===== */
.st-key-topbar{padding:8px 12px}
.st-key-topbar [data-testid="stMarkdownContainer"] p{margin:0}
.st-key-nav [data-testid="stRadioGroup"]{flex-wrap:nowrap!important}
.st-key-nav label[data-testid="stRadioOption"]{padding:7px 13px!important}
.st-key-nav label[data-testid="stRadioOption"] p{font-size:.85rem!important}
.st-key-tb_tune{width:fit-content}
.st-key-tb_tune button{white-space:nowrap;width:auto;min-height:38px}
/* ===== Monitoring window pills ===== */
.st-key-mon_w{display:flex;justify-content:flex-end;margin:0 0 .6rem 0}
.st-key-mon_w [data-testid="stRadioGroup"]{flex-direction:row;gap:.35rem}
.st-key-mon_w label[data-testid="stRadioOption"]{padding:6px 14px;border-radius:999px;border:1px solid rgba(255,255,255,.2);background:rgba(255,255,255,.05);margin:0}
.st-key-mon_w label[data-testid="stRadioOption"]>div>div:first-child{display:none}
.st-key-mon_w label[data-testid="stRadioOption"] p{color:rgba(243,238,246,.7)!important;margin:0;font-weight:500}
.st-key-mon_w label[data-testid="stRadioOption"][data-selected="true"]{background:linear-gradient(135deg,#bfdbfe,#3b82f6);border-color:transparent}
.st-key-mon_w label[data-testid="stRadioOption"][data-selected="true"] p{color:#0b1220!important;font-weight:600}
/* ===== Top bar alignment ===== */
.st-key-topbar [data-testid="stColumn"]{display:flex;flex-direction:column;justify-content:center}
.st-key-topbar [data-testid="stElementContainer"]{margin:0!important}
.st-key-topbar [data-testid="stVerticalBlock"]{gap:0!important}
.st-key-nav label[data-testid="stRadioOption"]{height:40px;box-sizing:border-box;display:flex;align-items:center}
.st-key-tb_tune{margin-right:12px}
.st-key-tb_tune button{height:40px!important;min-height:40px!important}
.st-key-tb_user button{height:40px!important;width:40px!important;min-width:40px!important}
/* ===== Buttons: one size and radius across the app ===== */
.stButton>button,.stDownloadButton>button,[data-testid="stFormSubmitButton"]>button{height:40px!important;min-height:40px!important;border-radius:14px!important;padding:0 1.2rem!important;display:inline-flex;align-items:center;justify-content:center;white-space:nowrap}
/* ===== Top bar: centered brand, right-aligned actions ===== */
.st-key-topbar [data-testid="stColumn"]:first-child [data-testid="stMarkdownContainer"]{display:flex;align-items:center;min-height:48px}
.st-key-topbar [data-testid="stHorizontalBlock"] [data-testid="stHorizontalBlock"]{justify-content:flex-end}
.st-key-topbar [data-testid="stHorizontalBlock"] [data-testid="stHorizontalBlock"]>[data-testid="stColumn"]{width:auto!important;flex:0 0 auto!important;min-width:0!important}
.gs-brand{height:48px;align-items:center}
.gs-logo{margin:0}
/* ===== Paged table: compact, no stretched columns ===== */
.table-wrap.pg-table{margin-top:.2rem}
.pg-table table.dk{width:auto;min-width:100%}
.pg-table table.dk th,.pg-table table.dk td{padding:7px 18px;white-space:nowrap}
.pg-table table.dk th:first-child,.pg-table table.dk td:first-child{text-align:left}
/* ===== Brand: sit centered in the top bar ===== */
.gs-brand{position:relative;top:-6px}
/* ===== Compare tables: fit their content, no stretched columns ===== */
.cmp-table{margin-top:.4rem}
.cmp-table table.dk{width:100%;max-width:680px}
.cmp-table table.dk th,.cmp-table table.dk td{padding:8px 16px;white-space:nowrap}
.cmp-table table.dk th:first-child,.cmp-table table.dk td:first-child{text-align:left}
/* ===== Phone layout (screens 768px and narrower) ===== */
@media (max-width: 768px){
 header[data-testid="stHeader"]{display:none!important}
 .block-container{padding:12px 12px 120px 12px!important;max-width:100%!important}
 .welcome{font-size:1.35rem!important}
 .card{padding:14px!important}
 .stButton>button,.stDownloadButton>button,[data-testid="stFormSubmitButton"]>button{width:100%!important}
 /* Navbar becomes a bottom tab bar */
 .st-key-topbar{position:fixed!important;left:8px;right:8px;bottom:8px;top:auto!important;z-index:999;border-radius:22px!important;padding:6px 8px!important;margin:0!important}
 .st-key-topbar [data-testid="stColumn"]:first-child{display:none!important}
 .st-key-topbar [data-testid="stHorizontalBlock"]{flex-wrap:nowrap!important;gap:6px!important}
 .st-key-topbar [data-testid="stColumn"]:nth-child(2){flex:1 1 0!important;min-width:0!important;width:auto!important}
 .st-key-topbar [data-testid="stColumn"]:nth-child(3){flex:0 0 auto!important;width:auto!important;min-width:0!important}
 .st-key-nav [data-testid="stRadioGroup"]{justify-content:flex-start!important}
 .st-key-nav label[data-testid="stRadioOption"]{padding:6px 10px!important;height:40px!important}
 .st-key-nav label[data-testid="stRadioOption"] p{font-size:.72rem!important}
 /* Threshold and avatar become icon-only buttons */
 .st-key-tb_tune{margin-right:4px}
 .st-key-tb_tune button{min-width:40px!important;padding:0 8px!important}
 .st-key-tb_tune button p{font-size:0!important}
 .st-key-tb_tune button p span{font-size:1.1rem!important}
 .st-key-tb_user button{margin:0}
 /* Tables scroll inside their own box */
 .table-wrap{overflow-x:auto!important}
 table.dk{font-size:.8rem!important}
}
/* ===== Phone: smaller type and tighter spacing ===== */
@media (max-width: 768px){
 .stApp h1{font-size:1.15rem!important}
 .stApp h2,.stApp h3{font-size:.95rem!important}
 .stApp p,.stApp label,.stApp .stMarkdown{font-size:.82rem!important}
 .ctitle{font-size:.92rem!important}
 .card,.result{border-radius:18px!important;padding:12px!important}
 .stButton>button,.stDownloadButton>button,[data-testid="stFormSubmitButton"]>button{height:36px!important;min-height:36px!important;font-size:.82rem!important}
 .st-key-topbar{padding:4px 6px!important}
 .st-key-nav label[data-testid="stRadioOption"]{height:34px!important;padding:4px 8px!important}
 .st-key-nav label[data-testid="stRadioOption"] p{font-size:.68rem!important}
 table.dk th,table.dk td{padding:5px 8px!important;font-size:.72rem!important}
 .block-container{padding-top:8px!important}
}
/* ===== Phone bottom taskbar: compact ===== */
@media (max-width: 768px){
 .st-key-topbar{bottom:6px!important;left:6px!important;right:6px!important;border-radius:18px!important;padding:3px 6px!important;min-height:0!important}
 .st-key-topbar [data-testid="stVerticalBlock"],.st-key-topbar [data-testid="stHorizontalBlock"]{gap:4px!important;min-height:0!important}
 .st-key-topbar [data-testid="stElementContainer"]{min-height:0!important}
 .st-key-nav label[data-testid="stRadioOption"]{height:28px!important;min-height:28px!important;padding:0 7px!important;border-radius:999px!important}
 .st-key-nav label[data-testid="stRadioOption"] p{font-size:.62rem!important;line-height:1!important}
 .st-key-nav label[data-testid="stRadioOption"] p span{font-size:.7rem!important}
 .st-key-tb_tune button,.st-key-tb_user button{height:28px!important;min-height:28px!important;min-width:28px!important;width:28px!important;padding:0!important}
 .st-key-tb_tune button{width:auto!important;padding:0 6px!important}
 .st-key-tb_tune button p span{font-size:.85rem!important}
 .st-key-tb_user button{border-radius:50%!important}
 .st-key-topbar [data-testid="stColumn"]{padding:0!important}
 .block-container{padding-bottom:84px!important}
}
/* ===== Phone taskbar: icon-only tabs, no scrollbar ===== */
@media (max-width: 768px){
 .st-key-nav label[data-testid="stRadioOption"]{height:32px!important;min-height:32px!important;padding:0 9px!important}
 .st-key-nav label[data-testid="stRadioOption"] p{font-size:0!important;line-height:1!important}
 .st-key-nav label[data-testid="stRadioOption"] p span{font-size:1.05rem!important}
 .st-key-nav [data-testid="stRadioGroup"]{gap:2px!important;overflow:hidden!important;scrollbar-width:none!important}
 .st-key-nav [data-testid="stRadioGroup"]::-webkit-scrollbar{display:none!important}
 .st-key-nav [data-testid="stRadioGroup"]>div{flex:0 0 auto!important}
 .st-key-nav label[data-testid="stRadioOption"]::after{top:-4px!important;right:-4px!important;font-size:.55rem!important;min-width:14px!important;height:14px!important}
}
/* ===== Phone: show the logo only, and stop KPI row clipping ===== */
@media (max-width: 768px){
 .st-key-topbar [data-testid="stColumn"]:first-child{display:flex!important;flex:0 0 auto!important;width:auto!important;min-width:0!important}
 .st-key-topbar .gs-bn,.st-key-topbar .gs-bs{display:none!important}
 .st-key-topbar .gs-brand{padding-left:0!important;height:auto!important;top:0!important}
 .st-key-topbar .gs-logo{width:30px!important;height:30px!important}
 .st-key-topbar .gs-logo svg{width:16px!important;height:16px!important}
}
/* ===== Taskbar click feedback (desktop + phone) ===== */
@keyframes navPillIn{from{transform:scale(.86);opacity:.4}to{transform:scale(1);opacity:1}}
@keyframes navIconPop{0%{transform:scale(.7)}55%{transform:scale(1.22)}100%{transform:scale(1)}}
@keyframes navDotPop{from{transform:scale(0)}to{transform:scale(1)}}
.st-key-nav label[data-testid="stRadioOption"]{transition:transform .18s cubic-bezier(.22,1,.36,1),background .25s,box-shadow .25s,border-color .25s!important;will-change:transform}
.st-key-nav label[data-testid="stRadioOption"]:active{transform:scale(.9)!important}
.st-key-nav label[data-testid="stRadioOption"][data-selected="true"]{animation:navPillIn .35s cubic-bezier(.22,1,.36,1)}
.st-key-nav label[data-testid="stRadioOption"][data-selected="true"] p span{display:inline-block;animation:navIconPop .45s cubic-bezier(.22,1,.36,1)}
.st-key-nav label[data-testid="stRadioOption"]::after{animation:navDotPop .4s .15s cubic-bezier(.34,1.56,.64,1) both}
.st-key-tb_tune button,.st-key-tb_user button{transition:transform .15s,background .25s!important}
.st-key-tb_tune button:active,.st-key-tb_user button:active{transform:scale(.92)!important}
@media (prefers-reduced-motion: reduce){
 .st-key-nav label[data-testid="stRadioOption"],.st-key-nav label[data-testid="stRadioOption"] p span,.st-key-nav label[data-testid="stRadioOption"]::after{animation:none!important;transition:none!important}
}
/* ===== Phone: center the Sentinel logo in the taskbar ===== */
@media (max-width: 768px){
 .st-key-topbar [data-testid="stColumn"]:first-child{align-self:center!important}
 .st-key-topbar [data-testid="stColumn"]:first-child [data-testid="stMarkdownContainer"]{min-height:0!important;height:auto!important;display:flex!important;align-items:center!important}
 .st-key-topbar [data-testid="stColumn"]:first-child [data-testid="stMarkdownContainer"] p{margin:0!important}
 .st-key-topbar .gs-brand{position:relative!important;top:-4px!important;height:auto!important;margin:0!important;align-items:center!important}
}
/* ===== Sentinel logo: white mark, no colored disc ===== */
.gs-logo{background:rgba(255,255,255,.12)!important;border:1.5px solid #ffffff!important;box-shadow:0 4px 14px rgba(0,0,0,.18)!important}
.gs-logo img{display:block}
.gs-logo svg,.gs-logo svg *{stroke:#ffffff!important;fill:none}
.gs-logo svg circle[fill]:not([fill="none"]){fill:#ffffff!important}
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)

@st.cache_resource
def load_detector():
    return FraudDetector()


@st.cache_data
def load_samples():
    p = ROOT / "data" / "consistency_samples.csv"
    return pd.read_csv(p) if p.exists() else None


det = load_detector()
samples = load_samples()
NAV = {
    "Dashboard": ":material/dashboard: Dashboard",
    "Check Transaction": ":material/manage_search: Check Transaction",
    "Model Analysis": ":material/analytics: Model Analysis",
    "Upload Data": ":material/upload_file: Upload Data",
    "Monitoring": ":material/monitoring: Monitoring",
    "Insight": ":material/lightbulb: Insight",
}


def set_data(raw, source):
    st.session_state.proba = det.predict_proba(raw)
    st.session_state.raw = raw
    st.session_state.source = source
    st.session_state.err = None
    st.session_state.pop("tx_idx", None)
    st.session_state.pop("sel_True", None)
    st.session_state.nav = "Dashboard"
    st.session_state.opening = True


def load_upload():
    up = st.session_state.get("uploader")
    if up is None:
        return
    try:
        raw = pd.read_excel(up) if up.name.lower().endswith((".xlsx", ".xls")) else pd.read_csv(up)
        det.validate(raw)
        set_data(raw, up.name)
    except Exception as e:
        msg = str(e)
        if msg.startswith("Missing columns"):
            msg = "Kolom wajib tidak ditemukan: " + msg.split(":", 1)[1].strip() + ". File harus memiliki kolom Time, V1–V28, dan Amount."
        elif "non-numeric" in msg:
            msg = "Kolom fitur (Time, V1–V28, Amount) memiliki nilai kosong atau bukan angka. Periksa kembali isi file."
        else:
            msg = "File tidak dapat dibaca. Gunakan file CSV atau Excel (.xlsx) dengan format yang sesuai."
        st.session_state.err = msg


def clear_data():
    for k in ("raw", "proba", "source", "err", "cmp", "cmp_1", "cmp_2", "cmp_3", "cmp_4", "pg", "tx_idx", "sel_True", "sel_False"):
        st.session_state.pop(k, None)


if "nav" not in st.session_state:
    st.session_state.nav = "Upload Data"

if not st.session_state.get("user"):
    st.markdown("<style>section[data-testid='stSidebar']{display:none}</style>", unsafe_allow_html=True)
    st.markdown('<div style="height:10vh"></div>', unsafe_allow_html=True)
    _, mid, _ = st.columns([1, 1.5, 1])
    with mid:
        with st.container(border=True):
            st.markdown('<div class="cta-marker"></div>', unsafe_allow_html=True)
            st.markdown(
                '<div style="display:flex;justify-content:center;align-items:center;gap:10px;font-size:1.5rem;font-weight:700;color:#f3eef6;padding-top:16px">'
                '<img src="data:image/png;base64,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" alt="Sentinel" style="width:34px;height:34px;object-fit:contain">Sentinel</div>'
                '<div class="csub" style="margin:.4rem 0 1.2rem">Enter your username to continue</div>',
                unsafe_allow_html=True,
            )
            with st.form("login_form", border=False):
                uname = st.text_input("Username", placeholder="e.g. Rakha", max_chars=32, label_visibility="collapsed")
                ok = st.form_submit_button("Continue →", use_container_width=True)
            if ok:
                clean = uname.strip()
                if clean:
                    st.session_state.user = clean
                    st.rerun()
                else:
                    st.warning("Please enter a username.")
    st.stop()


def logout():
    st.session_state.pop("user", None)


EYE = (
    '<svg width="24" height="24" viewBox="0 0 24 24" fill="none" stroke="#fff" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">'
    '<path d="M2 12s3.8-6.5 10-6.5S22 12 22 12s-3.8 6.5-10 6.5S2 12 2 12z"/><circle cx="12" cy="12" r="3.5"/>'
    '<circle cx="12" cy="12" r="1.2" fill="#fff" stroke="none"/><path d="M12 2.5v2M12 19.5v2" opacity=".6"/></svg>'
)


def nav_badges(n_flag, has_data):
    """Small badges on menu items: fraud count (Dashboard) and an orange dot when no data is loaded (Upload Data)."""
    base = '.st-key-nav [data-testid="stRadioGroup"]>div:nth-child(%d) label::after'
    rules = []
    if has_data and n_flag:
        txt = "99+" if n_flag > 99 else str(n_flag)
        rules.append(
            base % (list(NAV).index("Dashboard") + 1)
            + '{content:"%s";min-width:22px;height:22px;padding:0 7px;box-sizing:border-box;border-radius:999px;display:flex;align-items:center;justify-content:center;'
            'background:linear-gradient(135deg,#fb7185,#e11d48);color:#f3eef6;font-size:.68rem;font-weight:700;box-shadow:0 4px 12px rgba(244,63,94,.45)}' % txt
        )
    if not has_data:
        rules.append(
            base % (list(NAV).index("Upload Data") + 1)
            + '{content:"";width:9px;height:9px;border-radius:50%;background:#fb923c;box-shadow:0 0 10px #fb923c}'
        )
    return "<style>" + "".join(rules) + "</style>"


has_data = st.session_state.get("raw") is not None
uname = html.escape(st.session_state.get("user", "User"))
source = html.escape(str(st.session_state.get("source") or "No data loaded"))

with st.container(key="topbar"):
    c_brand, c_nav, c_act = st.columns([1.3, 5.2, 1.5], vertical_alignment="center")
    with c_brand:
        st.markdown(
            f'<div class="gs-brand"><div class="gs-logo"><img src="data:image/png;base64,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" alt="Sentinel" style="width:70%;height:70%;object-fit:contain"></div>'
            '<div><div class="gs-bn">Sentinel</div><div class="gs-bs">Fraud detection workspace</div></div></div>',
            unsafe_allow_html=True,
        )
    with c_nav:
        page = st.radio("Navigation", list(NAV), format_func=NAV.get, key="nav", horizontal=True, label_visibility="collapsed")
    with c_act:
        a1, a2 = st.columns(2, vertical_alignment="center")
        with a1, st.container(key="tb_tune"):
            with st.popover(":material/tune: Threshold"):
                st.markdown("**Fraud threshold**")
                thr = st.slider("Fraud threshold", 0.01, 0.99, float(round(det.threshold, 2)), 0.01)
        with a2, st.container(key="tb_user"):
            with st.popover(uname[:1].upper() or "U"):
                st.markdown(
                    f'<div class="gs-user"><div class="gs-av">{uname[:1].upper() or "U"}<i></i></div>'
                    f'<div><div class="gs-un">{uname}</div><div class="gs-us">{source}</div></div></div>',
                    unsafe_allow_html=True,
                )
                st.button("Switch account", on_click=logout, icon=":material/logout:", use_container_width=True)

n_flag = int((st.session_state.proba >= thr).sum()) if has_data else 0
st.markdown(nav_badges(n_flag, has_data), unsafe_allow_html=True)


def current():
    raw = st.session_state.get("raw")
    if raw is None:
        return None
    p = st.session_state.proba
    flag = (p >= thr).astype(int)
    return raw.assign(fraud_probability=p, is_fraud=flag, label=np.where(flag == 1, "FRAUD", "NORMAL"))


def badge(label):
    return f'<span class="badge {"bad" if label == "FRAUD" else "ok"}">{label}</span>'


def html_table(d, cls=""):
    return f'<div class="table-wrap{" " + cls if cls else ""}">{d.to_html(escape=False, border=0, classes="dk")}</div>'


def tiles(items, three=False):
    cells = "".join(
        f'<div class="tile"><div class="tv">{v}</div><div class="tl">{l}</div>' + (f'<div class="td {k}">{s}</div>' if s else "") + "</div>"
        for v, l, s, k in items
    )
    return f'<div class="tiles{" three" if three else ""}">{cells}</div>'


def header(sub):
    uname = html.escape(st.session_state.get("user", "User"))
    st.markdown(
        f'<div class="hdr"><div><div class="welcome">Welcome, <span class="name">{uname}</span></div><div class="wsub2">{sub}</div></div>'
        f'<div class="hright"><span class="status"><i></i>Model active · XGBoost · ONNX</span></div></div>',
        unsafe_allow_html=True,
    )


CHART_HTML = """
<!doctype html><html><head><meta charset="utf-8"><style>
@import url('https://fonts.googleapis.com/css2?family=Poppins:wght@400;500;600&family=Space+Grotesk:wght@500;600;700&display=swap');
html,body{margin:0;padding:0;background:rgba(8,14,28,.55);color:#f3eef6;font-family:Poppins,'Segoe UI',sans-serif;overflow:hidden}
.bar{display:flex;flex-wrap:wrap;gap:8px;align-items:center;height:44px}
button{font:500 13px Poppins,'Segoe UI',sans-serif;color:#f3eef6;background:transparent;border:1.5px solid rgba(255,255,255,.45);border-radius:14px;height:34px;padding:0 16px;cursor:pointer;display:inline-flex;align-items:center;transition:background .2s,border-color .2s}
button:hover{border-color:#bfdbfe}
button.on{background:linear-gradient(135deg,#93c5fd,#2563eb);border-color:transparent}
.sp{flex:1}.z{padding:0 12px;min-width:34px;justify-content:center}
#wrap{position:relative;height:300px}
canvas{display:block;width:100%;height:100%;cursor:crosshair;touch-action:pan-y;outline:none}
canvas.drag{cursor:grabbing}
#tip{position:absolute;pointer-events:none;background:rgba(8,14,28,.96);border:1px solid rgba(191,219,254,.4);border-radius:12px;padding:8px 12px;font-size:12px;line-height:1.55;white-space:nowrap;opacity:0;transition:opacity .15s,left .12s,top .12s}
#tip b{font-size:13px}
@media(max-width:700px){.z{display:none}button{padding:0 12px}}
</style></head><body>
<div class="bar">
 <button id="b-hour" class="on">Hourly</button><button id="b-rank">Score Ranking</button><span class="sp"></span>
 <button class="z" id="zin" title="Zoom in">＋</button><button class="z" id="zout" title="Zoom out">－</button><button class="z" id="zreset">Reset</button>
</div>
<div id="wrap"><canvas id="c" tabindex="0"></canvas><div id="tip"></div></div>
<script>
const D = __DATA__;
const cv = document.getElementById('c'), g = cv.getContext('2d'), tip = document.getElementById('tip');
const M = {l:52, r:18, t:18, b:42};
let mode='hour', W=0, H=0, grow=0, t0=null, hover=-1, drag=null, view={}, anim=0;
const S = () => D[mode];
const n = () => S().y.length;
const clamp = (v,a,b) => Math.max(a, Math.min(b, v));

function resetView(){ view = {a:0, b:Math.max(1, S().initial-1)}; }
function setView(a, span){
  const max = Math.max(1, n()-1);
  span = clamp(span, Math.min(4,max), max);
  a = clamp(a, 0, max-span);
  view = {a:a, b:a+span};
}
const yMax = () => mode==='rank' ? 1.08 : Math.max(1, ...S().y)*1.25;
const pad = () => mode==='hour' ? .5 : 0;
const slot = () => (W-M.l-M.r)/(view.b-view.a+2*pad());
const X = i => M.l + (i-view.a+pad())*slot();
const Y = v => H-M.b - v/yMax()*(H-M.t-M.b);

// smooth curve that never overshoots the real values (monotone cubic)
function tangents(y){
  const d = y.slice(1).map((v,i)=>v-y[i]);
  return y.map((_,i)=>{
    const p = d[i-1], q = d[i];
    if(p===undefined || q===undefined || p*q<=0) return 0;
    return 2*p*q/(p+q);
  });
}
function trace(y, m, k){
  const dx = X(1)-X(0);
  g.moveTo(X(0), Y(y[0]*k));
  for(let i=0;i<y.length-1;i++)
    g.bezierCurveTo(X(i)+dx/3, Y((y[i]+m[i]/3)*k), X(i+1)-dx/3, Y((y[i+1]-m[i+1]/3)*k), X(i+1), Y(y[i+1]*k));
}
function draw(){
  if(!W) return;
  const s=S(), y=s.y.length>1 ? s.y : [s.y[0], s.y[0]], m=tangents(y);
  const col = ['#e9c3f2','96,165,250'];
  g.clearRect(0,0,W,H);
  g.font = "11px Poppins,'Segoe UI',sans-serif"; g.lineWidth=1;

  // sumbu Y
  const ticks = mode==='rank' ? [0,.25,.5,.75,1] : (()=>{const st=Math.max(1,Math.ceil(yMax()/4)),a=[];for(let v=0;v<=yMax();v+=st)a.push(v);return a;})();
  g.textAlign='right'; g.textBaseline='middle';
  ticks.forEach(v=>{
    g.strokeStyle='rgba(255,255,255,.07)'; g.beginPath(); g.moveTo(M.l,Y(v)); g.lineTo(W-M.r,Y(v)); g.stroke();
    g.fillStyle='#bfb3c7'; g.fillText(mode==='rank'?v.toFixed(2):v, M.l-8, Y(v));
  });
  // sumbu X
  g.textAlign='center'; g.textBaseline='top';
  const step = Math.max(1, Math.ceil((view.b-view.a)/Math.max(2,Math.floor((W-M.l-M.r)/48))));
  for(let i=Math.ceil(view.a/step)*step; i<=Math.min(view.b, n()-1); i+=step)
    g.fillText(i+s.offset, X(i), H-M.b+8);
  g.fillText(s.xlabel, (M.l+W-M.r)/2, H-14);
  g.save(); g.translate(11,(M.t+H-M.b)/2); g.rotate(-Math.PI/2); g.fillText(s.ylabel,0,-6); g.restore();

  g.save(); g.beginPath(); g.rect(M.l, 0, W-M.l-M.r, H-M.b+2); g.clip();
  if(mode==='hour'){
    // batang membulat bergradasi
    const w = clamp(slot()*.64, 2, 46);
    s.y.forEach((v,i)=>{
      const x=X(i)-w/2, top=Y(v*grow), h=Math.max(Y(0)-top, 3*grow), r=Math.min(w/2,8,h);
      const gr=g.createLinearGradient(0,Y(0)-h,0,Y(0));
      if(i===hover){ gr.addColorStop(0,'#fff'); gr.addColorStop(1,'#c98fdb'); }
      else if(v>0){ gr.addColorStop(0,'#bfdbfe'); gr.addColorStop(1,'rgba(138,107,151,.45)'); }
      else { gr.addColorStop(0,'rgba(96,165,250,.2)'); gr.addColorStop(1,'rgba(96,165,250,.2)'); }
      g.beginPath(); g.moveTo(x,Y(0)); g.lineTo(x,Y(0)-h+r); g.arcTo(x,Y(0)-h,x+r,Y(0)-h,r); g.arcTo(x+w,Y(0)-h,x+w,Y(0)-h+r,r); g.lineTo(x+w,Y(0)); g.closePath();
      g.fillStyle=gr; g.shadowColor='#60a5fa'; g.shadowBlur = i===hover?16:(v>0?8:0); g.fill(); g.shadowBlur=0;
    });
  } else {
    const grad = g.createLinearGradient(0,M.t,0,H-M.b);
    grad.addColorStop(0,'rgba('+col[1]+',.55)'); grad.addColorStop(1,'rgba('+col[1]+',0)');
    g.beginPath(); trace(y,m,grow); g.lineTo(X(y.length-1),Y(0)); g.lineTo(X(0),Y(0)); g.closePath(); g.fillStyle=grad; g.fill();
    g.beginPath(); trace(y,m,grow); g.strokeStyle=col[0]; g.lineWidth=2.6; g.lineJoin='round'; g.shadowColor=col[0]; g.shadowBlur=10; g.stroke(); g.shadowBlur=0;
    g.setLineDash([5,5]); g.lineWidth=1; g.strokeStyle='rgba(251,113,133,.7)';
    g.beginPath(); g.moveTo(M.l,Y(D.thr)); g.lineTo(W-M.r,Y(D.thr)); g.stroke(); g.setLineDash([]);
  }
  g.restore();
  if(mode==='rank'){ g.fillStyle='#fda4af'; g.textAlign='right'; g.textBaseline='bottom'; g.fillText('Threshold '+D.thr.toFixed(2)+' · '+D.nf.toLocaleString('en-US')+' flagged', W-M.r, M.t-4); }

  // titik aktif
  if(hover>=0 && hover<n()){
    const px=X(hover), py=Y(s.y[hover]*grow);
    if(mode==='rank'){
      g.setLineDash([3,4]); g.strokeStyle='rgba(255,255,255,.4)'; g.lineWidth=1.2;
      g.beginPath(); g.moveTo(px,M.t); g.lineTo(px,H-M.b); g.stroke(); g.setLineDash([]);
      g.fillStyle='rgba(233,195,242,.2)'; g.beginPath(); g.arc(px,py,13,0,7); g.fill();
      g.fillStyle='#fff'; g.beginPath(); g.arc(px,py,5,0,7); g.fill();
    }
    tip.innerHTML = s.tips[hover];
    const left = px+16+tip.offsetWidth>W ? px-16-tip.offsetWidth : px+16;
    tip.style.left=Math.max(0,left)+'px';
    tip.style.top=clamp(py-tip.offsetHeight/2, 0, H-M.b-tip.offsetHeight)+'px';
    tip.style.opacity=1;
  } else tip.style.opacity=0;
}
function rise(){
  cancelAnimationFrame(anim); t0=null; grow=0;
  const f = t => { if(t0===null) t0=t; const k=Math.min(1,(t-t0)/1600); grow=1-Math.pow(1-k,3); draw(); if(k<1) anim=requestAnimationFrame(f); };
  anim=requestAnimationFrame(f);
}
function resize(){
  const w=cv.clientWidth, h=cv.clientHeight; if(!w) return;
  W=w; H=h; const r=window.devicePixelRatio||1;
  cv.width=w*r; cv.height=h*r; g.setTransform(r,0,0,r,0,0);
  draw();
}
const idxAt = x => clamp(Math.round(view.a-pad()+(x-M.l)/slot()), 0, n()-1);
cv.addEventListener('pointerdown', e=>{ drag={x:e.offsetX, a:view.a}; cv.setPointerCapture(e.pointerId); cv.classList.add('drag'); hover=idxAt(e.offsetX); draw(); });
cv.addEventListener('pointermove', e=>{
  if(drag){ const span=view.b-view.a; setView(drag.a-(e.offsetX-drag.x)/(W-M.l-M.r)*span, span); }
  hover=idxAt(e.offsetX); draw();
});
const end = ()=>{ drag=null; cv.classList.remove('drag'); };
cv.addEventListener('pointerup', end); cv.addEventListener('pointercancel', end);
cv.addEventListener('pointerleave', ()=>{ if(!drag){ hover=-1; draw(); } });
function zoom(f, c){
  const span=view.b-view.a; c = c===undefined ? view.a+span/2 : c;
  const ns = clamp(span*f, Math.min(4,n()-1), Math.max(1,n()-1));
  setView(c-(c-view.a)*ns/span, ns); draw();
}
cv.addEventListener('wheel', e=>{ if(!e.ctrlKey) return; e.preventDefault(); zoom(e.deltaY>0?1.25:.8, idxAt(e.offsetX)); }, {passive:false});
cv.addEventListener('keydown', e=>{
  if(e.key!=='ArrowLeft' && e.key!=='ArrowRight') return;
  e.preventDefault();
  hover = clamp((hover<0?Math.round(view.a):hover)+(e.key==='ArrowRight'?1:-1), 0, n()-1);
  const span=view.b-view.a;
  if(hover<view.a) setView(hover,span); if(hover>view.b) setView(hover-span,span);
  draw();
});
document.getElementById('zin').onclick=()=>zoom(.6);
document.getElementById('zout').onclick=()=>zoom(1.6);
document.getElementById('zreset').onclick=()=>{ resetView(); rise(); };
['rank','hour'].forEach(k=>document.getElementById('b-'+k).onclick=()=>{
  mode=k; hover=-1; resetView();
  document.querySelectorAll('#b-rank,#b-hour').forEach(b=>b.classList.toggle('on', b.id==='b-'+k));
  try{ sessionStorage.setItem('chartmode',k); }catch(e){}
  rise();
});
try{ if(sessionStorage.getItem('chartmode')==='rank') document.getElementById('b-rank').click(); }catch(e){}
resetView();
new ResizeObserver(resize).observe(cv);
let shown=false;
new IntersectionObserver(es=>{
  const r=es[es.length-1].intersectionRatio;
  if(r>=.55 && !shown){ shown=true; resize(); rise(); }
  else if(r===0 && shown){ shown=false; cancelAnimationFrame(anim); grow=0; draw(); }
},{threshold:[0,.55]}).observe(cv);
</script></body></html>
"""


def chart_data(res):
    hrs = (res["Time"] // 3600).astype(int)
    flag = res["is_fraud"] == 1
    nf = int(flag.sum())

    # peringkat skor: dibatasi supaya browser tetap ringan walau CSV-nya besar
    order = res["fraud_probability"].sort_values(ascending=False, kind="stable")
    top = res.loc[order.index[: max(500, min(nf + 200, 5000))]]
    rank_tips = [
        f"<b>Rank {i}</b><br>Transaction #{idx}<br>Score {p:.2%}<br>Amount {a:,.2f} · Hour {h}<br>{lab}"
        for i, (idx, p, a, h, lab) in enumerate(
            zip(top.index, top["fraud_probability"], top["Amount"], hrs.loc[top.index], top["label"]), start=1
        )
    ]

    hours = np.arange(0, int(hrs.max()) + 2)
    fraud = hrs[flag].value_counts().reindex(hours, fill_value=0)
    total = hrs.value_counts().reindex(hours, fill_value=0)
    amount = res.loc[flag, "Amount"].groupby(hrs[flag]).sum().reindex(hours, fill_value=0)
    hour_tips = [
        f"<b>Hour {h}</b><br>{int(f)} fraud of {int(t)} transactions<br>Flagged amount {a:,.2f}"
        for h, f, t, a in zip(hours, fraud, total, amount)
    ]

    return {
        "thr": float(thr),
        "nf": nf,
        "rank": {"y": top["fraud_probability"].astype(float).tolist(), "tips": rank_tips, "offset": 1,
                 "initial": min(len(top), max(40, nf * 4)), "xlabel": "Transaction rank (highest score first)", "ylabel": "Fraud score"},
        "hour": {"y": fraud.astype(int).tolist(), "tips": hour_tips, "offset": 0,
                 "initial": len(hours), "xlabel": "Hours since first transaction", "ylabel": "Fraud count"},
    }


def _detect_phone():
    try:
        ua = st.context.headers.get("User-Agent", "")
    except Exception:
        return False
    return any(k in ua for k in ("Mobile", "Android", "iPhone", "iPad"))


IS_PHONE = _detect_phone()
PHONE_SCALE = 0.8


def embed(html, height):
    if hasattr(st, "iframe"):  # newer Streamlit
        st.iframe(html, height=height)
    else:  # older Streamlit
        import streamlit.components.v1 as components
        components.html(html, height=height)


def show_chart(res):
    embed(CHART_HTML.replace("__DATA__", json.dumps(chart_data(res))), 300 if IS_PHONE else 372)


WIDGET_BASE = """<!doctype html><html><head><meta charset="utf-8"><style>
@import url('https://fonts.googleapis.com/css2?family=Poppins:wght@400;500;600;700&family=Space+Grotesk:wght@500;600;700&display=swap');
*{box-sizing:border-box}
html,body{margin:0;padding:0;overflow:hidden;color:#f3eef6;font-family:Poppins,'Segoe UI',sans-serif;background:transparent}
h3,.v,.val{font-family:'Space Grotesk',Poppins,sans-serif;font-weight:700;letter-spacing:-.015em}
.box{background:linear-gradient(165deg,rgba(255,255,255,.14),rgba(255,255,255,.035) 42%,rgba(8,14,28,.5));border:1px solid rgba(255,255,255,.16);border-radius:24px;box-shadow:inset 0 1px 0 rgba(0,0,0,0.55)}
h3{margin:0;font-size:15px;font-weight:600}.sub{font-size:11px;color:rgba(243,238,246,.55)}
__CSS__
</style></head><body>__BODY__<script>
const D = __DATA__;
const ease = k => 1-Math.pow(1-k,3);
// animation plays once, the first time the widget scrolls into view
function onSeen(fn,off){
  let shown=false;
  new IntersectionObserver(es=>{ const r=es[es.length-1].intersectionRatio;
    if(r>=.4 && !shown){shown=true;fn();}
    else if(r===0 && shown){shown=false;if(off)off();}
  },{threshold:[0,.4]}).observe(document.body);
}
let _raf=0;
function tween(ms,step){ cancelAnimationFrame(_raf); let t0=null; const f=t=>{ if(t0===null)t0=t; const k=Math.min(1,(t-t0)/ms); step(ease(k)); if(k<1)_raf=requestAnimationFrame(f); }; _raf=requestAnimationFrame(f); }
__JS__
</script></body></html>"""


def widget(css, body, js, data, height):
    html = WIDGET_BASE.replace("__CSS__", css).replace("__BODY__", body).replace("__JS__", js).replace("__DATA__", json.dumps(data))
    embed(html, height)


def kpi_cards(res):
    hrs = (res["Time"] // 3600).astype(int)
    idx = np.arange(0, int(hrs.max()) + 1)
    flag = res["is_fraud"] == 1
    total = hrs.value_counts().reindex(idx, fill_value=0)
    fraud = hrs[flag].value_counts().reindex(idx, fill_value=0)
    amount = res.loc[flag, "Amount"].groupby(hrs[flag]).sum().reindex(idx, fill_value=0)
    n, nf = len(res), int(flag.sum())
    run_total, run_fraud, run_amount = total.cumsum(), fraud.cumsum(), amount.cumsum()
    run_rate = (run_fraud / run_total.replace(0, np.nan)).fillna(0)
    icon = {
        "total": '<path d="M3 7h18v12H3z"/><path d="M3 11h18"/>',
        "fraud": '<path d="M12 4l9 16H3z"/><path d="M12 10v4M12 17v.5"/>',
        "rate": '<path d="M5 19L19 5"/><circle cx="7" cy="7" r="2.5"/><circle cx="17" cy="17" r="2.5"/>',
        "amount": '<circle cx="12" cy="12" r="8.5"/><path d="M12 7v10M15 9.5c-1-1.5-6-1.5-6 .8s6 1.2 6 3.5-5 2.3-6 .7"/>',
    }
    cards = [
        {"label": "Total transactions", "value": n, "dec": 0, "unit": "", "color": "#60a5fa", "icon": icon["total"], "spark": run_total.tolist()},
        {"label": "Fraud detected", "value": nf, "dec": 0, "unit": "", "color": "#fb7185", "icon": icon["fraud"], "spark": run_fraud.astype(int).tolist()},
        {"label": "Fraud rate", "value": nf / n * 100, "dec": 2, "unit": "%", "color": "#7dd3fc", "icon": icon["rate"], "spark": run_rate.tolist()},
        {"label": "Flagged amount", "value": float(res.loc[flag, "Amount"].sum()), "dec": 0, "unit": "", "color": "#e0f2fe", "icon": icon["amount"], "spark": run_amount.tolist()},
    ]
    css = """
.g{display:grid;grid-template-columns:repeat(4,1fr);gap:12px}
.k{height:146px;padding:14px 16px;position:relative;overflow:hidden;transition:transform .2s,border-color .2s;animation:up .5s ease backwards}
.k:hover{transform:translateY(-3px);border-color:var(--c)}
@keyframes up{from{opacity:0;transform:translateY(14px)}}
.top{display:flex;align-items:center;gap:10px;font-size:12px;color:rgba(243,238,246,.7)}
.ic{width:32px;height:32px;border-radius:11px;display:flex;align-items:center;justify-content:center;background:color-mix(in srgb,var(--c) 18%,transparent);color:var(--c);flex:none}
.v{font-size:28px;font-weight:700;margin-top:6px;white-space:nowrap}
.sp{position:absolute;left:16px;right:18px;bottom:12px;height:40px}
.sp svg{width:100%;height:100%;overflow:visible;animation:draw 1.4s cubic-bezier(.22,1,.36,1) .2s backwards}
@keyframes draw{from{clip-path:inset(-10px 100% -10px 0)}to{clip-path:inset(-10px -10px -10px 0)}}
.dot{position:absolute;right:-4px;width:8px;height:8px;margin-top:-4px;border-radius:50%;background:#fff;box-shadow:0 0 0 3px color-mix(in srgb,var(--c) 40%,transparent),0 0 10px var(--c);animation:fade .3s 1.4s backwards}
@keyframes fade{from{opacity:0}}
@media(max-width:700px){.g{grid-template-columns:1fr 1fr}.v{font-size:22px}}
"""
    js = """
const g=document.querySelector('.g');
D.forEach((c,i)=>{
  const raw=c.spark.length>1?c.spark:[c.spark[0],c.spark[0]];
  const m=Math.min(raw.length,16), v=Array.from({length:m},(_,j)=>raw[Math.round(j*(raw.length-1)/(m-1))]);
  const max=Math.max(...v)||1, x=j=>j/(m-1)*100, y=j=>36-v[j]/max*32;
  // monotone curve: smooth, never overshoots the real values
  const d=v.slice(1).map((_,j)=>y(j+1)-y(j)), t=v.map((_,j)=>{const a=d[j-1],b=d[j]; return a===undefined?b:b===undefined?a:a*b<=0?0:2*a*b/(a+b);});
  let path=`M${x(0)},${y(0)}`; const h=100/(m-1)/3;
  for(let j=0;j<m-1;j++) path+=` C${x(j)+h},${y(j)+t[j]/3} ${x(j+1)-h},${y(j+1)-t[j+1]/3} ${x(j+1)},${y(j+1)}`;
  const el=document.createElement('div'); el.className='box k'; el.style.setProperty('--c',c.color); el.style.animationDelay=(i*90)+'ms';
  el.innerHTML=`<div class="top"><span class="ic"><svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">${c.icon}</svg></span>${c.label}</div><div class="v">0</div>
  <div class="sp" title="Running trend over time"><svg viewBox="0 0 100 40" preserveAspectRatio="none"><defs><linearGradient id="g${i}" x1="0" y1="0" x2="0" y2="1"><stop offset="0" stop-color="${c.color}" stop-opacity=".35"/><stop offset="1" stop-color="${c.color}" stop-opacity="0"/></linearGradient></defs>
  <path d="${path} L100,40 L0,40 Z" fill="url(#g${i})"/><path d="${path}" fill="none" stroke="${c.color}" stroke-width="2" stroke-linecap="round" vector-effect="non-scaling-stroke"/></svg><span class="dot" style="top:${y(m-1)/40*100}%"></span></div>`;
  g.appendChild(el);
});
const show=k=>document.querySelectorAll('.v').forEach((e,i)=>{ const c=D[i];
  e.textContent=(c.value*k).toLocaleString('en-US',{minimumFractionDigits:c.dec,maximumFractionDigits:c.dec})+c.unit; });
onSeen(()=>{
  document.querySelectorAll('.sp svg,.dot').forEach(e=>{e.style.animation='none';e.offsetHeight;e.style.animation='';});
  tween(1200,show);
},()=>{
  cancelAnimationFrame(_raf); show(0);
  document.querySelectorAll('.sp svg,.dot').forEach(e=>{e.style.animation='none';});
});
"""
    widget(css, '<div class="g"></div>', js, cards, 330 if IS_PHONE else 154)


def donut(res):
    nf = int(res["is_fraud"].sum())
    data = {"fraud": nf, "normal": len(res) - nf}
    css = """
.box{height:406px;padding:20px;display:flex;flex-direction:column;align-items:center}
h3{align-self:flex-start}
.wrap{position:relative;width:230px;height:230px;margin:26px 0}
svg{transform:rotate(-90deg)}
circle{fill:none;stroke-width:22;transition:stroke-width .2s;cursor:pointer}circle:hover{stroke-width:28}
.mid{position:absolute;inset:0;display:flex;flex-direction:column;align-items:center;justify-content:center;pointer-events:none}
.mid b{font-size:32px}
.leg{display:flex;gap:18px;font-size:13px}.leg i{display:inline-block;width:10px;height:10px;border-radius:50%;margin-right:6px}
"""
    body = """<div class="box"><h3>Fraud vs Normal</h3>
<div class="wrap"><svg width="230" height="230" viewBox="0 0 230 230"><circle id="n" cx="115" cy="115" r="95" stroke="#334155"/><circle id="f" cx="115" cy="115" r="95" stroke="#fb7185"/></svg>
<div class="mid"><b id="pc"></b><span class="sub" id="cap"></span></div></div>
<div class="leg"><span><i style="background:#fb7185"></i>Fraud <b id="lf"></b></span><span><i style="background:#334155"></i>Normal <b id="ln"></b></span></div></div>"""
    js = """
const C=2*Math.PI*95, tot=D.fraud+D.normal, pf=D.fraud/tot, $=i=>document.getElementById(i);
$('lf').textContent=D.fraud.toLocaleString('en-US'); $('ln').textContent=D.normal.toLocaleString('en-US');
const base=()=>{ $('pc').textContent=(pf*100).toFixed(pf<.01?2:1)+'%'; $('cap').textContent='fraud detected'; };
function draw(k){
  const a=pf*C*k, b=(1-pf)*C*k;
  $('f').style.strokeDasharray=a+' '+C; $('n').style.strokeDasharray=b+' '+C; $('n').style.strokeDashoffset=-a;
}
[['f','fraud','Fraud'],['n','normal','Normal']].forEach(([id,key,name])=>{
  $(id).onmouseenter=()=>{ $('pc').textContent=D[key].toLocaleString('en-US'); $('cap').textContent=name; };
  $(id).onmouseleave=base;
});
base(); draw(0); onSeen(()=>tween(1400,draw),()=>{cancelAnimationFrame(_raf);draw(0);});
"""
    widget(css, body, js, data, 408)


BAR_CSS = """
.box{height:378px;padding:18px 20px}
.cols{display:flex;align-items:flex-end;gap:6px;height:270px;margin-top:20px}
.col{flex:1;height:100%;display:flex;flex-direction:column;justify-content:flex-end;align-items:center;gap:5px;font-size:10px;color:#bfb3c7}
.col .bar{width:100%;border-radius:8px 8px 3px 3px;height:0;transition:height 1s cubic-bezier(.22,1,.36,1),filter .2s}
.col:hover .bar{filter:brightness(1.35)}
.row{margin-top:22px;font-size:12px}.row .lab{display:flex;justify-content:space-between;margin-bottom:6px;color:#d8cfdd}
.track{height:12px;border-radius:99px;background:rgba(255,255,255,.07);overflow:hidden}
.track .bar{height:100%;width:0;border-radius:99px;background:linear-gradient(90deg,#2563eb,#bfdbfe);transition:width 1.1s cubic-bezier(.22,1,.36,1)}
"""


def score_hist(res):
    counts = np.histogram(res["fraud_probability"], bins=10, range=(0, 1))[0]
    data = [{"v": int(c), "lab": f"{i / 10:.1f}", "tip": f"Score {i / 10:.1f}–{(i + 1) / 10:.1f}: {c:,} transactions",
             "color": "#fb7185" if (i + 1) / 10 > thr else "#60a5fa"} for i, c in enumerate(counts)]
    js = """
const max=Math.log1p(Math.max(...D.map(d=>d.v)))||1, box=document.querySelector('.cols');
D.forEach((d,i)=>{ const c=document.createElement('div'); c.className='col'; c.title=d.tip;
  c.innerHTML=`<span>${d.v.toLocaleString('en-US')}</span><div class="bar" style="background:${d.color};transition-delay:${i*60}ms"></div><span>${d.lab}</span>`; box.appendChild(c); });
onSeen(
  ()=>document.querySelectorAll('.bar').forEach((b,i)=>{b.style.transition='';b.offsetHeight;b.style.height=(D[i].v?Math.max(3,Math.log1p(D[i].v)/max*80):0)+'%';}),
  ()=>document.querySelectorAll('.bar').forEach(b=>{b.style.transition='none';b.style.height='0';})
);
"""
    widget(BAR_CSS, '<div class="box"><h3>Score Distribution</h3><div class="sub">log scale</div><div class="cols"></div></div>', js, data, 380)


def amount_bars(res):
    groups = pd.cut(res.loc[res["is_fraud"] == 1, "Amount"], [-np.inf, 10, 50, 100, 500, np.inf], labels=["≤ 10", "10 – 50", "50 – 100", "100 – 500", "> 500"])
    data = [{"lab": str(k), "v": int(v)} for k, v in groups.value_counts(sort=False).items()]
    js = """
const max=Math.max(...D.map(d=>d.v))||1, box=document.querySelector('.box');
D.forEach((d,i)=>{ const r=document.createElement('div'); r.className='row';
  r.innerHTML=`<div class="lab"><span>${d.lab}</span><b>${d.v.toLocaleString('en-US')}</b></div><div class="track"><div class="bar" style="transition-delay:${i*100}ms"></div></div>`; box.appendChild(r); });
onSeen(
  ()=>document.querySelectorAll('.bar').forEach((b,i)=>{b.style.transition='';b.offsetHeight;b.style.width=(D[i].v/max*100)+'%';}),
  ()=>document.querySelectorAll('.bar').forEach(b=>{b.style.transition='none';b.style.width='0';})
);
"""
    widget(BAR_CSS, '<div class="box"><h3>Fraud by Amount</h3></div>', js, data, 380)


def pick(col, label, options):
    """Dropdown selection only, not typeable."""
    try:
        return col.selectbox(label, options, filter_mode=None)
    except TypeError:  # older Streamlit has no filter_mode: show as choice buttons
        return col.radio(label, options, horizontal=True)


def pick_columns(res, ids):
    """Comparison table: one column per transaction."""
    rows = res.loc[ids]
    base = pd.DataFrame({
        "Prob. fraud": rows["fraud_probability"].map("{:.4f}".format),
        "Result": rows["label"].map(badge),
        "Amount": rows["Amount"].map("{:,.2f}".format),
        "Hour": (rows["Time"] // 3600).astype(int).astype(str),
    })
    if "Class" in rows.columns:
        base["Actual class"] = rows["Class"].astype(str)
    base.index = [f"#{i}" for i in ids]
    return base.T


@getattr(st, "fragment", lambda f: f)  # only this part reruns
def detail_section(res):
    h, dl = st.columns([3, 2], vertical_alignment="center")
    h.markdown('<div class="ctitle" style="padding:6px 4px">Transaction Details</div>', unsafe_allow_html=True)
    d1, d2 = dl.columns(2)
    ek = (st.session_state.get("source"), len(res), round(float(thr), 4))
    cache = st.session_state.setdefault("_export", {})
    if cache.get("key") != ek:
        cache.clear()
        cache["key"] = ek
    if "csv" not in cache:
        cache["csv"] = res.to_csv(index=False).encode()
    if "xlsx" in cache:
        d1.download_button("⬇️ Excel (.xlsx)", cache["xlsx"], "detection_results.xlsx",
                           "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet", use_container_width=True)
    elif d1.button("Prepare Excel (.xlsx)", use_container_width=True):
        try:
            with st.spinner("Preparing Excel file..."):
                xbuf = io.BytesIO()
                with pd.ExcelWriter(xbuf, engine="openpyxl") as xw:
                    res.to_excel(xw, index=False, sheet_name="Results")
                cache["xlsx"] = xbuf.getvalue()
            st.rerun(scope="fragment")
        except ImportError:
            d1.error("Excel needs openpyxl")
    d2.download_button("⬇️ CSV", cache["csv"], "detection_results.csv", "text/csv", use_container_width=True)

    f1, f2, f3 = st.columns([1.3, 1.3, 1])
    kind = pick(f1, "Show", ["All", "FRAUD", "NORMAL"])
    order = pick(f2, "Sort by", ["Highest score", "Lowest score", "Largest amount", "Latest time"])
    size = pick(f3, "Rows per page", [10, 20, 50])
    col, asc = {"Highest score": ("fraud_probability", False), "Lowest score": ("fraud_probability", True),
                "Largest amount": ("Amount", False), "Latest time": ("Time", False)}[order]
    view = res if kind == "All" else res[res["label"] == kind]
    view = view.sort_values(col, ascending=asc, kind="stable")

    base_opts = list(view.index[:500])
    kept = [st.session_state.get(f"cmp_{n}") for n in range(1, 5)]
    kept = [i for i in kept if i is not None and i in res.index]
    options = base_opts + [i for i in kept if i not in base_opts]
    ids = []
    if len(res) < 2:
        st.info("Cannot compare: only 1 transaction was uploaded (need at least 2).")
    elif len(options) < 2:
        st.info("Cannot compare: fewer than 2 transactions match this filter.")
    else:
        fmt = lambda i: f"#{i} · {res.at[i, 'fraud_probability']:.1%} · {res.at[i, 'Amount']:,.2f}"
        st.markdown('<div class="muted" style="margin:.2rem 0 .35rem">Compare transactions (2–4)</div>', unsafe_allow_html=True)
        with st.form("cmp_form", border=False):
            c1, c2, c3, c4, btn = st.columns([1.4, 1.4, 1.4, 1.4, 0.9], vertical_alignment="center")
            picks = [
                col.selectbox(f"Tx {n}", options, index=None, placeholder=f"Tx {n}" + (" (opt)" if n > 2 else ""),
                              key=f"cmp_{n}", format_func=fmt, label_visibility="collapsed")
                for n, col in enumerate((c1, c2, c3, c4), start=1)
            ]
            submitted = btn.form_submit_button("Compare", use_container_width=True)
        seen, dup_msgs = {}, []
        for n, val in enumerate(picks, start=1):
            if val is None or val not in res.index:
                continue
            if val in seen:
                dup_msgs.append(f"Transaction #{val} is already selected in Tx {seen[val]} (duplicate in Tx {n}).")
            else:
                seen[val] = n
        ids = list(seen)
        if dup_msgs:
            st.warning(" ".join(dup_msgs))
        elif submitted and len(ids) == 1:
            st.warning("Please select at least 2 different transactions to compare.")
    if len(ids) >= 2:
        st.markdown(html_table(pick_columns(res, ids), "cmp-table"), unsafe_allow_html=True)
        feats = [c for c in det.features if c.startswith("V") and c in res.columns]
        if feats:
            vals = res.loc[ids, feats]
            spread = (vals.max() - vals.min()).sort_values(ascending=False).head(8)
            diff = vals[spread.index].T.apply(lambda c: c.map("{:,.3f}".format))
            diff.columns = [f"#{i}" for i in ids]
            st.markdown('<div class="muted" style="margin-top:.8rem">Most different features</div>' + html_table(diff, "cmp-table"), unsafe_allow_html=True)

    if view.empty:
        st.info("No transactions match this filter.")
        return
    pages = (len(view) - 1) // size + 1
    st.session_state.pg = min(max(st.session_state.get("pg", 1), 1), pages)
    start = (st.session_state.pg - 1) * size
    show = view.iloc[start : start + size]
    d = pd.DataFrame({"Time": show["Time"].map("{:,.0f}".format), "Amount": show["Amount"].map("{:,.2f}".format)})
    if "Class" in show.columns:
        d["Class"] = show["Class"]
    d["Prob. fraud"] = show["fraud_probability"].map("{:.4f}".format)
    d["Result"] = show["label"].map(badge)
    pg_dir = st.session_state.get("pg_dir", "next")
    st.markdown(html_table(d, f"pg-table pg-{pg_dir}-{st.session_state.pg % 2}"), unsafe_allow_html=True)

    def move(step):
        st.session_state.pg += step
        st.session_state.pg_dir = "next" if step > 0 else "prev"

    a, b, c = st.columns([1, 2, 1], vertical_alignment="center")
    a.button("← Previous", on_click=move, args=(-1,), disabled=st.session_state.pg <= 1, use_container_width=True)
    b.markdown(f'<div class="muted" style="text-align:center">Page {st.session_state.pg} of {pages:,} · {len(view):,} transactions</div>', unsafe_allow_html=True)
    c.button("Next →", on_click=move, args=(1,), disabled=st.session_state.pg >= pages, use_container_width=True)


def page_upload():
    header("Add transaction data")
    st.markdown('<div style="height:7vh"></div>', unsafe_allow_html=True)
    _, mid, _ = st.columns([1, 2, 1])
    with mid:
        with st.container(border=True):
            st.markdown('<div class="cta-marker"></div>', unsafe_allow_html=True)
            st.markdown('<div class="ctitle center" style="padding:22px 0 14px;font-size:1.4rem">Upload transactions</div>', unsafe_allow_html=True)
            st.file_uploader("CSV or Excel file", type=["csv", "xlsx"], key="uploader", on_change=load_upload, label_visibility="collapsed")
            st.markdown('<div class="muted" style="text-align:center;font-size:.85rem;margin-bottom:10px">Format file: kolom <b>Time</b>, <b>V1–V28</b>, dan <b>Amount</b> wajib ada; kolom <b>Class</b> opsional.</div>', unsafe_allow_html=True)
            demo_csv, demo_xlsx = ROOT / "data" / "demo_upload.csv", ROOT / "data" / "demo_upload.xlsx"
            if demo_csv.exists() or demo_xlsx.exists():
                d1, d2 = st.columns(2)
                if demo_csv.exists():
                    d1.download_button("Unduh demo (CSV)", demo_csv.read_bytes(), "demo_upload.csv", "text/csv", use_container_width=True)
                if demo_xlsx.exists():
                    d2.download_button("Unduh demo (XLSX)", demo_xlsx.read_bytes(), "demo_upload.xlsx", "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet", use_container_width=True)
                st.markdown('<div class="muted" style="text-align:center;font-size:.8rem;margin:8px 0 12px">File demo: seluruh data uji dataset ULB, 56.746 transaksi yang tidak dipakai saat pelatihan, dengan 95 fraud (0,17%) seperti data asli.</div>', unsafe_allow_html=True)
            if st.session_state.get("err"):
                st.error(st.session_state.err)
            if st.session_state.get("raw") is not None:
                st.markdown(f'<div class="muted" style="text-align:center">Loaded: {st.session_state.source} · {len(st.session_state.raw):,} rows</div>', unsafe_allow_html=True)
                st.button("Clear data", on_click=clear_data, use_container_width=True)
    st.markdown('<div style="height:14vh"></div>', unsafe_allow_html=True)


def page_dashboard():
    header("Suspicious transaction overview")
    res = current()
    if res is None:
        with st.container(border=True):
            st.markdown('<div class="ctitle center" style="padding:8px 0">No data yet</div>', unsafe_allow_html=True)
            st.button("Upload data", on_click=lambda: st.session_state.update(nav="Upload Data"), use_container_width=True)
        return
    kpi_cards(res)

    left, right = st.columns([2.1, 1])
    with left:
        with st.container(border=True):
            st.markdown('<div class="card-marker"></div><div class="ctitle">Fraud Trend</div>', unsafe_allow_html=True)
            show_chart(res)
    with right:
        donut(res)

    c1, c2, c3 = st.columns(3)
    with c1:
        top = res.sort_values("fraud_probability", ascending=False).head(5)
        rows = "".join(
            f'<div class="wrow"><div class="wico">{i + 1}</div><div class="wmid"><div class="wname">Transaction #{idx}</div>'
            f'<div class="wsub">Amount {r.Amount:,.2f} · Hour {int(r.Time // 3600)}</div></div>'
            f'<div class="wright"><div class="wprice" style="color:{"#fb7185" if r.label == "FRAUD" else "#60a5fa"}">{r.fraud_probability:.1%}</div></div></div>'
            for i, (idx, r) in enumerate(top.iterrows())
        )
        st.markdown(f'<div class="card topcard"><div class="ctitle" style="margin-bottom:.4rem">Most Suspicious</div>{rows}</div>', unsafe_allow_html=True)
    with c2:
        score_hist(res)
    with c3:
        amount_bars(res)

    names = ["Details"] + (["Evaluation"] if "Class" in res.columns else [])
    with st.container(border=True):
        st.markdown('<div class="card-marker"></div>', unsafe_allow_html=True)
        tabs = st.tabs(names)
        with tabs[0]:
            detail_section(res)
        if len(tabs) > 1:
            with tabs[1]:
                tp = int(((res.is_fraud == 1) & (res.Class == 1)).sum())
                fp = int(((res.is_fraud == 1) & (res.Class == 0)).sum())
                fn = int(((res.is_fraud == 0) & (res.Class == 1)).sum())
                pr = tp / (tp + fp) if tp + fp else 0
                rc = tp / (tp + fn) if tp + fn else 0
                f1 = 2 * pr * rc / (pr + rc) if pr + rc else 0
                st.markdown(
                    '<div class="ctitle" style="padding:6px 4px">Evaluation against actual labels</div>'
                    + tiles([
                        (f"{pr:.3f}", "Precision", "", ""), (f"{rc:.3f}", "Recall", "", ""), (f"{f1:.3f}", "F1", "", ""),
                        (f"{tp}", "Fraud caught", "", "ok"), (f"{fn}", "Fraud missed", "", "bad" if fn else "ok"), (f"{fp}", "False alarms", "", "bad" if fp else "ok"),
                    ], three=True),
                    unsafe_allow_html=True,
                )


def page_single():
    raw = st.session_state.get("raw")
    if raw is None:
        header("Check a single transaction")
        with st.container(border=True):
            st.markdown('<div class="ctitle center" style="padding:8px 0">Upload data first to check transactions</div>', unsafe_allow_html=True)
            st.markdown('<div class="muted" style="text-align:center">Go to Upload Data and load a CSV or XLSX file.</div>', unsafe_allow_html=True)
        return
    src = raw
    is_up = True
    header(f"Check a single transaction · {st.session_state.get('source', 'Uploaded data')}")
    left, right = st.columns([1, 1])
    with left:
        with st.container(border=True):
            st.markdown('<div class="card-marker"></div>', unsafe_allow_html=True)
            st.markdown('<div class="ctitle" style="padding:8px 6px">Choose a transaction</div>', unsafe_allow_html=True)
            limit = min(len(src), 2000)
            tag = "Tx" if is_up else "Sample"
            saved = min(st.session_state.get("tx_idx", 0), limit - 1)
            if f"sel_{is_up}" not in st.session_state:
                st.session_state[f"sel_{is_up}"] = saved
            i = st.selectbox(
                "Transaction", range(limit), key=f"sel_{is_up}",
                format_func=lambda k: f"{tag} #{k if is_up else k + 1} · Amount {src['Amount'].iloc[k]:,.2f}",
                label_visibility="collapsed",
            )
            st.session_state.tx_idx = i

            def step_tx(delta):
                nxt = max(0, min(limit - 1, st.session_state.get("tx_idx", 0) + delta))
                st.session_state.tx_idx = nxt
                st.session_state[f"sel_{is_up}"] = nxt

            p1, p2 = st.columns(2)
            p1.button("← Prev", on_click=step_tx, args=(-1,), disabled=i <= 0, use_container_width=True, key="tx_prev")
            p2.button("Next →", on_click=step_tx, args=(1,), disabled=i >= limit - 1, use_container_width=True, key="tx_next")
            row = src.iloc[[i]].copy()
            row["Time"] = st.number_input("Time (seconds)", value=float(row["Time"].iloc[0]), key=f"t_{is_up}_{i}")
            row["Amount"] = st.number_input("Amount", value=float(row["Amount"].iloc[0]), min_value=0.0, key=f"a_{is_up}_{i}")
            if "Class" in src.columns:
                st.caption(f"Actual label: {'FRAUD' if int(src['Class'].iloc[i]) == 1 else 'NORMAL'}")
    res = det.predict(row, thr).iloc[0]
    pr = float(res["fraud_probability"])
    bad = res["is_fraud"] == 1
    with right:
        st.markdown(
            f'<div class="result {"bad" if bad else "ok"}"><div class="muted">Fraud probability</div><div class="big">{pr:.2%}</div>'
            f'<div class="bar"><div style="width:{max(pr * 100, 1.5):.2f}%"></div></div>'
            f'<div class="verdict">{"🚨 FRAUD" if bad else "✅ NORMAL"}</div>'
            f'<div class="muted" style="margin-top:.4rem">Threshold {thr:.2f}</div></div>',
            unsafe_allow_html=True,
        )
    with st.expander("View all 30 features"):
        vals = row[det.features].T
        vals.columns = ["value"]
        vals["value"] = vals["value"].map("{:,.4f}".format)
        st.markdown(html_table(vals, "cmp-table"), unsafe_allow_html=True)


def psi(base_counts, cur_counts):
    """Population Stability Index: how far the score distribution has shifted from the baseline."""
    e = np.clip(base_counts / max(base_counts.sum(), 1), 1e-4, None)
    a = np.clip(cur_counts / max(cur_counts.sum(), 1), 1e-4, None)
    return float(np.sum((a - e) * np.log(a / e)))


def drift_status(v):
    if v < 0.1:
        return "Stable", "ok", "#60a5fa"
    if v < 0.25:
        return "Watch", "warn", "#fbbf24"
    return "Drift", "bad", "#fb7185"


def drift_badge(v):
    lab, cls, _ = drift_status(v)
    return f'<span class="badge {cls}">{lab}</span>'


DRIFT_CSS = """
#wrap{position:relative;height:270px;width:100%}
canvas{display:block;width:100%;height:100%;cursor:crosshair}
#tip{position:absolute;pointer-events:none;background:rgba(8,14,28,.96);border:1px solid rgba(191,219,254,.4);border-radius:12px;padding:8px 12px;font-size:12px;line-height:1.55;white-space:nowrap;opacity:0;transition:opacity .15s,left .12s,top .12s;color:#f3eef6}
"""

DRIFT_JS = """
const cv=document.getElementById('c'), g=cv.getContext('2d'), tip=document.getElementById('tip'), wrap=document.getElementById('wrap');
const P={l:46,r:16,t:20,b:34};
let W=0,H=0,pts=[],hover=-1,prog=0;
const maxV=()=>Math.max(0.3,Math.max(...D.map(r=>r.psi))*1.15);
const iw=()=>W-P.l-P.r, ih=()=>H-P.t-P.b;
function layout(){
  const n=D.length, mv=maxV();
  pts=D.map((r,i)=>({x:P.l+(n===1?iw()/2:i*iw()/(n-1)), y:P.t+ih()-(r.psi/mv)*ih(), r}));
}
function trace(list){
  g.beginPath();
  list.forEach((p,i)=>{ if(i===0) g.moveTo(p.x,p.y); else { const q=list[i-1], mx=(q.x+p.x)/2; g.bezierCurveTo(mx,q.y,mx,p.y,p.x,p.y); } });
}
function draw(){
  g.clearRect(0,0,W,H);
  const mv=maxV(), base=P.t+ih();
  g.font='11px Poppins, Segoe UI, sans-serif'; g.textBaseline='middle';
  [[0.1,'#fbbf24','Watch 0.10'],[0.25,'#fb7185','Drift 0.25']].forEach(([v,c,l])=>{
    if(v>mv) return;
    const y=P.t+ih()-(v/mv)*ih();
    g.save(); g.setLineDash([4,5]); g.strokeStyle=c; g.globalAlpha=.6;
    g.beginPath(); g.moveTo(P.l,y); g.lineTo(W-P.r,y); g.stroke(); g.restore();
    g.fillStyle=c; if(v<0.2){g.textAlign='left'; g.fillText(l,P.l+6,y-8);} else {g.textAlign='right'; g.fillText(l,W-P.r,y-8);}
  });
  g.fillStyle='rgba(243,238,246,.55)'; g.textAlign='right';
  [0,mv/2,mv].forEach(v=>{ g.fillText(v.toFixed(2), P.l-8, P.t+ih()-(v/mv)*ih()); });
  g.strokeStyle='rgba(255,255,255,.12)'; g.beginPath(); g.moveTo(P.l,base); g.lineTo(W-P.r,base); g.stroke();
  const n=pts.length;
  const vis=pts.map(p=>({x:p.x, y:base-(base-p.y)*prog, r:p.r}));
  const grd=g.createLinearGradient(0,P.t,0,base);
  grd.addColorStop(0,'rgba(96,165,250,.45)'); grd.addColorStop(1,'rgba(96,165,250,0)');
  trace(vis); g.lineTo(vis[n-1].x,base); g.lineTo(vis[0].x,base); g.closePath(); g.fillStyle=grd; g.fill();
  trace(vis); g.strokeStyle='#60a5fa'; g.lineWidth=2.5; g.lineJoin='round'; g.stroke();
  g.globalAlpha=Math.min(1,prog*1.6);
  vis.forEach(p=>{ g.beginPath(); g.arc(p.x,p.y,3,0,Math.PI*2); g.fillStyle=p.r.col; g.fill(); });
  g.globalAlpha=1;
  g.fillStyle='rgba(243,238,246,.6)'; g.textAlign='center';
  pts.forEach((p,i)=>{ if(n<=12||i%2===0) g.fillText(p.r.x+'h', p.x, base+16); });
  if(hover>=0 && hover<n){
    const p=pts[hover];
    g.save(); g.setLineDash([4,4]); g.strokeStyle='rgba(191,219,254,.7)';
    g.beginPath(); g.moveTo(p.x,P.t); g.lineTo(p.x,base); g.stroke(); g.restore();
    g.beginPath(); g.arc(p.x,p.y,6,0,Math.PI*2); g.fillStyle='#fff'; g.fill();
    g.beginPath(); g.arc(p.x,p.y,4,0,Math.PI*2); g.fillStyle=p.r.col; g.fill();
  }
}
function showTip(){
  const p=pts[hover];
  if(!p){ tip.style.opacity=0; return; }
  const r=p.r;
  tip.innerHTML='<b>'+r.t+'</b><br>PSI <b>'+r.psi.toFixed(4)+'</b> · '+r.st+'<br>'+r.n.toLocaleString('en-US')+' transactions · fraud '+r.rate.toFixed(2)+'%';
  tip.style.left=Math.min(Math.max(8,p.x+14), W-210)+'px';
  tip.style.top=Math.max(4,p.y-52)+'px';
  tip.style.opacity=1;
}
cv.addEventListener('mousemove',e=>{
  const x=e.clientX-cv.getBoundingClientRect().left; let best=-1, bd=Infinity;
  pts.forEach((p,i)=>{ const d=Math.abs(p.x-x); if(d<bd){bd=d;best=i;} });
  if(best!==hover){ hover=best; draw(); showTip(); }
});
cv.addEventListener('mouseleave',()=>{ hover=-1; draw(); tip.style.opacity=0; });
function size(){
  const dpr=window.devicePixelRatio||1; W=wrap.clientWidth; H=wrap.clientHeight;
  cv.width=W*dpr; cv.height=H*dpr; g.setTransform(dpr,0,0,dpr,0,0);
  layout(); draw(); if(hover>=0) showTip();
}
window.addEventListener('resize',size);
window.addEventListener('load',size);
size();
onSeen(()=>tween(1400,k=>{prog=k;draw();}), ()=>{prog=0;draw();});
"""


def drift_widget(df, w):
    rows = []
    for r in df.itertuples():
        lab, _, col = drift_status(r.psi)
        rows.append({"x": int(r.start), "t": f"{r.start}–{r.start + w} h", "psi": float(r.psi),
                     "n": int(r.n), "rate": float(r.rate), "st": lab, "col": col})
    widget(DRIFT_CSS, '<div id="wrap"><canvas id="c"></canvas><div id="tip"></div></div>', DRIFT_JS, rows, 300)


def page_monitor():
    header("Score drift & fraud rate monitoring")
    res = current()
    if res is None:
        with st.container(border=True):
            st.markdown('<div class="ctitle center" style="padding:8px 0">Upload data first to see monitoring</div>', unsafe_allow_html=True)
            st.button("Upload data", on_click=lambda: st.session_state.update(nav="Upload Data"), use_container_width=True)
        return
    w = st.radio("Window size", [1, 3, 6, 12], index=2, format_func=lambda h: f"{h}H",
                 horizontal=True, key="mon_w", label_visibility="collapsed")
    win = (res["Time"] // (w * 3600)).astype(int)
    bins = [0, 0.01, 0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 0.9, 1.0001]
    hist = lambda s: np.histogram(s, bins=bins)[0]
    MIN_N = 30  # PSI on tiny windows is noise, so they are shown but not scored
    idxs = sorted(win.unique())
    good = [i for i in idxs if (win == i).sum() >= MIN_N]
    base = hist(res.loc[win == good[0], "fraud_probability"]) if good else None
    rows = []
    for i in idxs:
        sub = res[win == i]
        ok = len(sub) >= MIN_N and base is not None
        rows.append({
            "start": int(i) * w, "w": w, "n": len(sub), "ok": ok,
            "rate": float(sub["is_fraud"].mean()) * 100,
            "mean": float(sub["fraud_probability"].mean()),
            "psi": psi(base, hist(sub["fraud_probability"])) if ok else float("nan"),
        })
    df = pd.DataFrame(rows)
    scored = df[df["ok"]]
    last = float(scored["psi"].iloc[-1]) if len(scored) else 0.0
    mx = float(scored["psi"].max()) if len(scored) else 0.0
    n_drift = int((scored["psi"] >= 0.25).sum())
    overall = float(res["is_fraud"].mean()) * 100

    st.markdown(
        '<div class="card"><div class="ctitle" style="margin-bottom:.4rem">Summary</div>'
        + tiles([
            (f"{last:.3f}", "Latest window PSI", "", ""),
            (f"{mx:.3f}", "Highest PSI", "", ""),
            (f"{n_drift}", "Drift windows", "", "bad" if n_drift else "ok"),
            (f"{overall:.2f}%", "Overall fraud rate", "", ""),
        ])
        + "</div>",
        unsafe_allow_html=True,
    )
    with st.container(border=True):
        st.markdown(
            '<div class="crow"><span class="ctitle">Score drift vs baseline</span>'
            f'<span class="chip">baseline: {df["start"].iloc[0]}–{df["start"].iloc[0] + w} h</span></div>'
            '<div class="csub" style="text-align:left;margin:.2rem 0 .4rem">PSI above 0.10 = shifting, above 0.25 = significant drift.</div>',
            unsafe_allow_html=True,
        )
        drift_widget(scored, w)
    disp = pd.DataFrame({
        "Window": [f"{r.start}–{r.start + w} h" for r in df.itertuples()],
        "Transactions": df["n"].map("{:,}".format),
        "Fraud rate": df["rate"].map("{:.2f}%".format),
        "Average score": df["mean"].map("{:.4f}".format),
        "PSI": [f"{v:.4f}" if ok else "—" for v, ok in zip(df["psi"], df["ok"])],
        "Status": [drift_badge(v) if ok else '<span class="muted">Low data</span>' for v, ok in zip(df["psi"], df["ok"])],
    }).set_index("Window")
    with st.container(border=True):
        st.markdown('<div class="ctitle" style="margin-bottom:.4rem">Per-window statistics</div>' + html_table(disp), unsafe_allow_html=True)
        if (~df["ok"]).any():
            st.markdown(f'<div class="muted" style="font-size:.8rem;margin-top:.4rem">Windows with fewer than {MIN_N} transactions are shown for reference only and are not scored for PSI.</div>', unsafe_allow_html=True)


def page_model():
    header("Model performance on test data")
    mp = MODEL_DIR / "metrics.json"
    if not mp.exists():
        st.info("models/metrics.json was not found.")
        return
    m = json.load(open(mp))
    f, cm = m["test_final"]["threshold_tuned"], m["confusion_matrix"]
    st.markdown(
        f'<div class="card"><div class="crow"><span class="ctitle">Final results · {m["best_model"]}</span><span class="chip">thr {det.threshold:.2f}</span></div>'
        + tiles([(f"{f['Precision']:.3f}", "Precision", "", ""), (f"{f['Recall']:.3f}", "Recall", "", ""), (f"{f['F1']:.3f}", "F1", "", ""),
                 (f"{f['PR-AUC']:.3f}", "PR-AUC", "", ""), (f"{cm['TP']}", "Fraud caught", "", "ok"), (f"{cm['FN']}", "Fraud missed", "", "bad"),
                 (f"{cm['FP']}", "False alarms", "", "bad"), (f"{cm['TN']:,}", "Correct normal", "", "ok"), (f"{f['Accuracy']:.4f}", "Accuracy", "misleading on imbalanced data", "")], three=True)
        + "</div>",
        unsafe_allow_html=True,
    )
    c1, c2 = st.columns(2)
    comp = pd.DataFrame(m["test_comparison_thr050"]).T.map("{:.3f}".format)
    c1.markdown(f'<div class="card"><div class="ctitle">Model comparison · before tuning (threshold 0.50)</div>{html_table(comp)}</div>', unsafe_allow_html=True)
    bp = ROOT / "docs" / "benchmark.csv"
    if bp.exists():
        bench = pd.read_csv(bp, index_col=0).T.map("{:,.3f}".format)
        c2.markdown(f'<div class="card"><div class="ctitle">Benchmark joblib vs ONNX</div>{html_table(bench)}</div>', unsafe_allow_html=True)
    else:
        c2.markdown('<div class="card"><div class="ctitle">Benchmark</div><div class="muted">No benchmark yet</div></div>', unsafe_allow_html=True)


INS_CSS = """
.box{height:378px;padding:18px 20px;display:flex;flex-direction:column}
.hd{display:flex;justify-content:space-between;align-items:flex-start;gap:10px}
.pills{display:flex;gap:6px}
.pill{font:600 11px Poppins,sans-serif;color:#f3eef6;background:rgba(255,255,255,.07);border:1px solid rgba(255,255,255,.18);border-radius:99px;padding:6px 12px;cursor:pointer;transition:.2s}
.pill.on{background:linear-gradient(135deg,#60a5fa,#2563eb);border-color:transparent}
.leg{display:flex;gap:14px;font-size:11px;margin-top:6px;color:#d8cfdd}.leg i{display:inline-block;width:9px;height:9px;border-radius:50%;margin-right:5px}
.cols{display:flex;gap:8px;flex:1;margin-top:14px;min-height:0}
.g{flex:1;display:flex;flex-direction:column;justify-content:flex-end;min-width:0}
.pair{display:flex;align-items:flex-end;gap:3px;flex:1}
.pair .bar{flex:1;height:0;border-radius:6px 6px 2px 2px;transition:height .9s cubic-bezier(.22,1,.36,1),filter .2s}
.pair .bar:hover{filter:brightness(1.35)}
.lab{height:20px;padding-top:6px;font-size:10px;text-align:center;color:#bfb3c7;white-space:nowrap}
.row{margin-top:14px;font-size:12px}.row .lab2{display:flex;justify-content:space-between;margin-bottom:6px;color:#d8cfdd}
.track{height:12px;border-radius:99px;background:rgba(255,255,255,.07);overflow:hidden}
.track .bar{height:100%;width:0;border-radius:99px;background:linear-gradient(90deg,#2563eb,#bfdbfe);transition:width 1.1s cubic-bezier(.22,1,.36,1)}
.track .bar.red{background:linear-gradient(90deg,#be123c,#fda4af)}
.plot{position:relative;flex:1;margin-top:10px;min-height:0}
svg{width:100%;height:100%;display:block}
.tip{position:absolute;pointer-events:none;background:rgba(8,14,28,.92);border:1px solid rgba(255,255,255,.18);border-radius:10px;padding:8px 10px;font-size:11px;line-height:1.5;opacity:0;transition:opacity .15s;white-space:nowrap}
"""


def ins_amount(S):
    a = S["amount"]
    nt, ft = sum(a["normal"]), sum(a["fraud"])
    data = {"labs": a["bins"], "nc": a["normal"], "fc": a["fraud"],
            "ns": [round(v / nt * 100, 1) for v in a["normal"]], "fs": [round(v / ft * 100, 1) for v in a["fraud"]]}
    body = """<div class="box"><div class="hd"><div><h3>Transaction amount</h3><div class="sub">Fraud vs normal, by amount range</div>
<div class="leg"><span><i style="background:#60a5fa"></i>Normal</span><span><i style="background:#fb7185"></i>Fraud</span></div></div>
<div class="pills"><span class="pill on" id="m-s">Share %</span><span class="pill" id="m-c">Count</span></div></div>
<div class="cols" id="cols"></div></div>"""
    js = """
let mode='s'; const cols=document.getElementById('cols');
D.labs.forEach((l,i)=>{const g=document.createElement('div');g.className='g';
 g.innerHTML=`<div class="pair"><div class="bar" style="background:#60a5fa"></div><div class="bar" style="background:#fb7185"></div></div><div class="lab">${l}</div>`;cols.appendChild(g);});
function render(){const n=mode==='s'?D.ns:D.nc,f=mode==='s'?D.fs:D.fc,mx=Math.max(...n,...f)||1;
 document.querySelectorAll('.pair').forEach((p,i)=>{const b=p.children;
  b[0].style.height=(n[i]/mx*100)+'%';b[1].style.height=(f[i]/mx*100)+'%';
  const u=mode==='s'?'%':' tx';b[0].title='Normal '+n[i].toLocaleString('en-US')+u;b[1].title='Fraud '+f[i].toLocaleString('en-US')+u;});}
['s','c'].forEach(k=>document.getElementById('m-'+k).onclick=()=>{mode=k;
 document.getElementById('m-s').classList.toggle('on',k==='s');document.getElementById('m-c').classList.toggle('on',k==='c');render();});
onSeen(render,()=>document.querySelectorAll('.pair .bar').forEach(b=>{b.style.transition='none';b.style.height='0';b.offsetHeight;b.style.transition='';}));
"""
    widget(INS_CSS, body, js, data, 380)


def ins_hourly(S):
    h = S["hourly"]
    data = {"hour": h["hour"], "fraud": h["fraud"], "total": h["total"],
            "rate": [round(f / t * 100, 3) if t else 0 for f, t in zip(h["fraud"], h["total"])]}
    body = """<div class="box"><div class="hd"><div><h3>Fraud by elapsed hour</h3><div class="sub">Hours since first transaction (not clock time)</div></div>
<div class="pills"><span class="pill on" id="m-r">Rate %</span><span class="pill" id="m-n">Count</span></div></div>
<div class="plot" id="plot"><svg id="svg"></svg><div class="tip" id="tip"></div></div></div>"""
    js = """
let mode='r',k=0,hv=-1,G={};const plot=document.getElementById('plot'),svg=document.getElementById('svg'),tip=document.getElementById('tip');
const val=i=>mode==='r'?D.rate[i]:D.fraud[i];
function smooth(P){const n=P.length,dx=[],m=[],t=[];for(let i=0;i<n-1;i++){dx[i]=P[i+1][0]-P[i][0];m[i]=(P[i+1][1]-P[i][1])/dx[i];}
t[0]=m[0];t[n-1]=m[n-2];for(let i=1;i<n-1;i++)t[i]=m[i-1]*m[i]<=0?0:(m[i-1]+m[i])/2;
for(let i=0;i<n-1;i++){if(m[i]===0){t[i]=0;t[i+1]=0;}else{const a=t[i]/m[i],b=t[i+1]/m[i],q=a*a+b*b;if(q>9){const r=3/Math.sqrt(q);t[i]=r*a*m[i];t[i+1]=r*b*m[i];}}}
let d=`M${P[0][0]},${P[0][1]}`;for(let i=0;i<n-1;i++){d+=` C${P[i][0]+dx[i]/3},${P[i][1]+t[i]*dx[i]/3} ${P[i+1][0]-dx[i]/3},${P[i+1][1]-t[i+1]*dx[i]/3} ${P[i+1][0]},${P[i+1][1]}`;}return d;}
function draw(){const W=plot.clientWidth,H=plot.clientHeight;if(!W||!H)return;const L=34,R=8,T=8,B=24,n=D.hour.length;
 const mx=(Math.max(...D.hour.map((_,i)=>val(i)))||1)*1.15,x=i=>L+(W-L-R)*i/(n-1),y=v=>T+(H-T-B)*(1-v/mx);
 G={W,L,R,n,x,y};const P=D.hour.map((_,i)=>[x(i),y(val(i))]);const line=smooth(P);
 let s=`<defs><linearGradient id="ag" x1="0" y1="0" x2="0" y2="1"><stop offset="0" stop-color="#fb7185" stop-opacity=".45"/><stop offset="1" stop-color="#fb7185" stop-opacity="0"/></linearGradient>
 <clipPath id="cp"><rect x="0" y="0" width="${W*k}" height="${H}"/></clipPath></defs>`;
 for(let t=0;t<=4;t++){const v=mx/1.15*t/4,yy=y(v);s+=`<line x1="${L}" x2="${W-R}" y1="${yy}" y2="${yy}" stroke="rgba(255,255,255,.08)"/><text x="${L-6}" y="${yy+3}" text-anchor="end" font-size="10" fill="#bfb3c7">${mode==='r'?v.toFixed(1):Math.round(v)}</text>`;}
 for(let i=0;i<n;i+=6)s+=`<text x="${x(i)}" y="${H-6}" text-anchor="middle" font-size="10" fill="#bfb3c7">${D.hour[i]}</text>`;
 s+=`<g clip-path="url(#cp)"><path d="${line} L${x(n-1)},${H-B} L${x(0)},${H-B} Z" fill="url(#ag)"/><path d="${line}" fill="none" stroke="#fb7185" stroke-width="2.5" stroke-linecap="round"/></g>`;
 if(hv>=0&&k===1)s+=`<line x1="${x(hv)}" x2="${x(hv)}" y1="${T}" y2="${H-B}" stroke="rgba(255,255,255,.25)"/><circle cx="${x(hv)}" cy="${y(val(hv))}" r="5" fill="#fff" stroke="#fb7185" stroke-width="2.5"/>`;
 svg.innerHTML=s;}
svg.onmousemove=e=>{if(k<1||!G.n)return;const r=svg.getBoundingClientRect(),mx=e.clientX-r.left;
 hv=Math.max(0,Math.min(G.n-1,Math.round((mx-G.L)/(G.W-G.L-G.R)*(G.n-1))));draw();
 tip.innerHTML=`<b>Hour ${D.hour[hv]}</b><br>${D.fraud[hv]} fraud of ${D.total[hv].toLocaleString('en-US')} tx<br>Rate ${D.rate[hv].toFixed(2)}%`;
 tip.style.left=Math.min(G.W-130,Math.max(0,G.x(hv)+12))+'px';tip.style.top='6px';tip.style.opacity=1;};
svg.onmouseleave=()=>{hv=-1;tip.style.opacity=0;draw();};
function play(){hv=-1;tip.style.opacity=0;tween(1300,v=>{k=v;draw();});}
['r','n'].forEach(m=>document.getElementById('m-'+m).onclick=()=>{mode=m;
 document.getElementById('m-r').classList.toggle('on',m==='r');document.getElementById('m-n').classList.toggle('on',m==='n');play();});
new ResizeObserver(draw).observe(plot);draw();onSeen(play,()=>{k=0;draw();});
"""
    widget(INS_CSS, body, js, data, 380)


def ins_corr(S):
    items = list(S["top_corr"].items())[:6]
    data = [{"lab": k, "v": round(v, 3)} for k, v in items]
    body = '<div class="box"><h3>Features most linked to fraud</h3><div class="sub">Absolute correlation with Class (PCA components)</div><div id="rows"></div></div>'
    js = """
const mx=Math.max(...D.map(d=>d.v))||1,rows=document.getElementById('rows');
D.forEach((d,i)=>{const r=document.createElement('div');r.className='row';
 r.innerHTML=`<div class="lab2"><span>${d.lab}</span><b>${d.v.toFixed(3)}</b></div><div class="track"><div class="bar" style="transition-delay:${i*80}ms"></div></div>`;rows.appendChild(r);});
onSeen(()=>document.querySelectorAll('.bar').forEach((b,i)=>{b.style.width=(D[i].v/mx*100)+'%';}),
 ()=>document.querySelectorAll('.bar').forEach(b=>{b.style.transition='none';b.style.width='0';b.offsetHeight;b.style.transition='';}));
"""
    widget(INS_CSS, body, js, data, 380)


def ins_result(cm, f):
    tot = cm["TP"] + cm["FN"]
    data = [{"lab": "Fraud caught", "v": cm["TP"], "mx": tot, "red": False, "txt": str(cm["TP"])},
            {"lab": "Fraud missed", "v": cm["FN"], "mx": tot, "red": True, "txt": str(cm["FN"])},
            {"lab": "False alarms (normal flagged)", "v": cm["FP"], "mx": tot, "red": True, "txt": str(cm["FP"])},
            {"lab": "Precision", "v": f["Precision"], "mx": 1, "red": False, "txt": f"{f['Precision'] * 100:.1f}%"},
            {"lab": "Recall", "v": f["Recall"], "mx": 1, "red": False, "txt": f"{f['Recall'] * 100:.1f}%"}]
    body = f'<div class="box"><h3>Detection result on test data</h3><div class="sub">{tot} fraud cases · precision {f["Precision"]:.3f} · recall {f["Recall"]:.3f}</div><div id="rows"></div></div>'
    js = """
const rows=document.getElementById('rows');
D.forEach((d,i)=>{const r=document.createElement('div');r.className='row';
 r.innerHTML=`<div class="lab2"><span>${d.lab}</span><b>${d.txt}</b></div><div class="track"><div class="bar ${d.red?'red':''}" style="transition-delay:${i*120}ms"></div></div>`;rows.appendChild(r);});
onSeen(()=>document.querySelectorAll('.bar').forEach((b,i)=>{b.style.width=(D[i].v/D[i].mx*100)+'%';}),
 ()=>document.querySelectorAll('.bar').forEach(b=>{b.style.transition='none';b.style.width='0';b.offsetHeight;b.style.transition='';}));
"""
    widget(INS_CSS, body, js, data, 380)


def page_insight():
    header("Insight & recommendations from the transaction data")
    if st.session_state.get("raw") is None:
        with st.container(border=True):
            st.markdown('<div class="ctitle center" style="padding:8px 0">Upload data first to see insights</div>', unsafe_allow_html=True)
            st.markdown('<div class="muted" style="text-align:center">Go to Upload Data and load a CSV or XLSX file.</div>', unsafe_allow_html=True)
        return
    sp = ROOT / "docs" / "insight_stats.json"
    if not sp.exists():
        st.info("docs/insight_stats.json was not found.")
        return
    S = json.load(open(sp))
    m = json.load(open(MODEL_DIR / "metrics.json"))
    f, cm = m["test_final"]["threshold_tuned"], m["confusion_matrix"]
    rate = S["fraud"] / S["rows"] * 100
    gap = '<div style="height:10px"></div>'
    c1, c2 = st.columns(2)
    c1.markdown(
        '<div class="card" style="min-height:150px"><div class="ctitle">Problem &amp; objective</div>'
        '<div class="muted" style="line-height:1.6;margin-top:.4rem">Digital card payments are exposed to fraud hidden among a very large volume of normal transactions. '
        'This analysis asks: (1) how rare and how different is fraud, (2) can a model separate it reliably, and (3) what should a payment operator do with the result.</div></div>',
        unsafe_allow_html=True,
    )
    c2.markdown(
        '<div class="card" style="min-height:150px"><div class="ctitle">Dataset</div>'
        f'<div class="muted" style="line-height:1.6;margin-top:.4rem">Credit Card Fraud Detection (Worldline &amp; ULB Machine Learning Group), kaggle.com/datasets/mlg-ulb/creditcardfraud. European cardholders, two days of September 2013. '
        f'{S["rows"]:,} transactions, {S["fraud"]} fraud. Variables: Time, V1–V28 (PCA-anonymised), Amount, Class. '
        'Not Indonesian data; V1–V28 cannot be interpreted directly.</div></div>',
        unsafe_allow_html=True,
    )
    st.markdown(
        tiles([(f"{S['rows']:,}", "Transactions", "", ""), (f"{S['fraud']}", "Fraud cases", "", "bad"),
               (f"{rate:.2f}%", "Fraud rate", "", "bad"), (f"{f['PR-AUC']:.3f}", "PR-AUC (test)", "", "ok"),
               (f"{f['Recall']:.3f}", "Recall (test)", "", ""), (f"{f['Precision']:.3f}", "Precision (test)", "", "")], three=True),
        unsafe_allow_html=True,
    )
    st.markdown(gap, unsafe_allow_html=True)
    a, b = st.columns(2)
    with a:
        ins_amount(S)
    with b:
        ins_hourly(S)
    c, d = st.columns(2)
    with c:
        ins_corr(S)
    with d:
        ins_result(cm, f)
    ins = (
        f"<li>Fraud is extremely rare: {S['fraud']} of {S['rows']:,} transactions ({rate:.2f}%), so accuracy alone is misleading; PR-AUC, recall and precision are used.</li>"
        f"<li>Fraud tends to be small: median amount {S['median_fraud']:.2f} vs {S['median_normal']:.2f} for normal; "
        f"{S['share_le1_fraud']*100:.1f}% of fraud is ≤1 vs {S['share_le1_normal']*100:.1f}% of normal transactions.</li>"
        f"<li>The model catches {cm['TP']} of {cm['TP'] + cm['FN']} fraud cases in the test set with {cm['FP']} false alarm(s); "
        "the test set holds few fraud cases, so these figures are indicative.</li>"
        "<li>V17, V14 and V12 correlate most with fraud, but they are PCA components and cannot be explained in business terms.</li>"
    )
    rec = (
        "<li>Apply extra checks (e.g. OTP or velocity limits) to repeated very-low-value transactions, a pattern consistent with card testing.</li>"
        f"<li>Tune the threshold to the operator's priority: the current threshold {det.threshold:.2f} favours precision; lowering it raises recall at the cost of more false alarms.</li>"
        "<li>Weigh fraud blocked against customers inconvenienced: every false alarm blocks a legitimate transaction, so review the false-alarm count before lowering the threshold.</li>"
        "<li>Monitor score drift (Monitoring page) and retrain regularly, because fraud patterns change over time.</li>"
    )
    st.markdown(gap, unsafe_allow_html=True)
    e, g = st.columns(2)
    olst = 'style="padding-left:1.2rem;margin:.6rem 0 0;line-height:1.65"'
    e.markdown(f'<div class="card" style="min-height:300px"><div class="ctitle">Key insights</div><ol class="muted" {olst}>{ins}</ol></div>', unsafe_allow_html=True)
    g.markdown(f'<div class="card" style="min-height:300px"><div class="ctitle">Recommendations</div><ol class="muted" {olst}>{rec}</ol></div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="muted" style="font-size:.8rem;margin:10px 4px 24px">Limitations: 2013 European data, 48-hour window, Time is elapsed seconds (not local clock time), small number of fraud cases in the test set.</div>',
        unsafe_allow_html=True,
    )


PAGES = {"Dashboard": page_dashboard, "Check Transaction": page_single, "Model Analysis": page_model, "Upload Data": page_upload, "Monitoring": page_monitor, "Insight": page_insight}
OPEN_CSS = """<style>
.st-key-page0{animation:openc .9s cubic-bezier(.22,1,.36,1) both!important}
@keyframes openc{from{clip-path:circle(0% at 50% 50%);opacity:0;transform:scale(.97)}to{clip-path:circle(150% at 50% 50%);opacity:1;transform:none}}
</style>"""
if st.session_state.pop("opening", False):
    st.markdown(OPEN_CSS, unsafe_allow_html=True)

with st.container(key=f"page{list(NAV).index(page)}"):
    PAGES[page]()
