const express = require('express');
const multer = require('multer');
const path = require('path');
const fs = require('fs');
const requireAuth = require('../middleware/auth');
const optionalAuth = require('../middleware/optionalAuth');
const {
  listViolations,
  getViolation,
  getViolationEvidence,
  createViolation,
  updateViolation,
  deleteViolation
} = require('../controllers/violationController');

const router = express.Router();
const uploadDirectory = path.join(__dirname, '..', '..', 'uploads');
fs.mkdirSync(uploadDirectory, { recursive: true });
const upload = multer({
  storage: multer.memoryStorage(),
  limits: { fileSize: 5 * 1024 * 1024 },
  fileFilter: (_req, file, callback) => {
    if (!['image/jpeg', 'image/jpg', 'image/png', 'image/webp'].includes(file.mimetype)) {
      return callback(new Error('Evidence must be a JPEG, PNG, or WebP image'));
    }
    return callback(null, true);
  }
});

router.get('/', optionalAuth, listViolations);
router.get('/:id/evidence', getViolationEvidence);
router.get('/:id', getViolation);
router.post('/', requireAuth, upload.single('evidence'), createViolation);
router.patch('/:id', requireAuth, updateViolation);
router.delete('/:id', requireAuth, deleteViolation);

module.exports = router;
