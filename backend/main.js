const express = require('express');
const bodyParser = require('body-parser');
const app = express();
const port = 4000;

// Koneksi ke database
const db = require('./config/database');

app.use(bodyParser.json());

/**
 * Endpoint: GET /order/:token_pesanan
 * Menampilkan informasi pembeli, status pesanan, dan detail produk yang dipesan
 */
app.get('/order/:token_pesanan', (req, res) => {
    const token = req.params.token_pesanan;

    const query = `
        SELECT 
            u.nama AS nama_pembeli,
            o.status AS status_pesanan,
            p.nama_produk,
            p.harga,
            d.jumlah_pesanan,
            (p.harga * d.jumlah_pesanan) AS total_harga_item
        FROM \`order\` o
        JOIN user u ON o.id_user = u.id
        JOIN detail_order d ON o.id = d.id_order
        JOIN produk p ON d.id_produk = p.id
        WHERE o.token_pesanan = ?;
    `;

    db.query(query, [token], (err, results) => {
        if (err) return res.status(500).json({ error: err });

        if (results.length === 0) {
            return res.status(404).json({ message: 'Pesanan tidak ditemukan' });
        }

        const response = {
            nama_pembeli: results[0].nama_pembeli,
            status_pesanan: results[0].status_pesanan,
            detail_pesanan: results.map(row => ({
                nama_produk: row.nama_produk,
                harga_satuan: row.harga,
                jumlah: row.jumlah_pesanan,
                total_item: row.total_harga_item
            }))
        };

        res.json(response);
    });
});


/**
 * Endpoint: POST /harga
 * Body JSON: { "nama_item": "Kopi Hitam" }
 * Mengembalikan harga berdasarkan nama produk
 */
app.post('/harga', (req, res) => {
    const { nama_item } = req.body;

    if (!nama_item) {
        return res.status(400).json({ message: 'nama_item harus diisi' });
    }

    const query = `SELECT nama_produk, harga FROM produk WHERE nama_produk = ?;`;

    db.query(query, [nama_item], (err, results) => {
        if (err) return res.status(500).json({ error: err });

        if (results.length === 0) {
            return res.status(404).json({ message: 'Item tidak ditemukan' });
        }

        res.json({
            nama_produk: results[0].nama_produk,
            harga: results[0].harga
        });
    });
});


// Jalankan server
app.listen(port, () => {
    console.log(`API berjalan di http://localhost:${port}`);
});
