const express = require('express');
const requireAuth = require('../middleware/auth');
const { register, login, currentUser } = require('../controllers/authController');

const router = express.Router();

router.post('/register', register);
router.post('/login', login);
router.get('/me', requireAuth, currentUser);

module.exports = router;
