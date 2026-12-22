# Christmas Piano Concert — Program

Program website for our private Christmas piano concert, hosted on GitHub Pages
(reached via a printed QR code).

## Program page

- `index.html` — the public program (mobile-first; what the QR code points to).
- `program.json` — running order. Re-export from the tool below and replace this file to change the order.

## Tools

- `tools/order.html` — drag-and-drop running-order planner with a live program preview.
  Order is saved in your browser (localStorage). Use **Download program.json** to
  export the final order for the program page.

Open locally: `python3 -m http.server 8766` then visit http://localhost:8766/tools/order.html
(or just open the file directly in a browser).

## Assets

`assets/` holds the fonts (Cormorant Garamond, Marcellus SC, Pinyon Script) copied from the
invitation (`~/christmas-invite/4-watercolor.html`) so the program matches it.
