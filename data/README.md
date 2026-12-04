# Dataset requirements

The demo writes a small original synthetic CSV from text in `src/demo.py`. The generated files stay under an ignored run directory. The research pipeline expects UTF-8 columns `text,label`, with exactly 0 for negative or 1 for positive. Preassigned research files also include `split` and optionally `group` for a property or other source boundary.

The published aggregate study uses the official Booking.com accommodation-reviews release in a local, noncommercial research scope. Its filtering and pairing choices are documented in the [reproduction guide](../docs/REPRODUCIBILITY.md). No source reviews, account metadata or teacher-supplied corpus are included.
