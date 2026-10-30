const mongoose = require('mongoose');

const categories = [
  'illegal_dumping',
  'water_pollution',
  'air_pollution',
  'deforestation',
  'noise_pollution',
  'wildlife',
  'chemical_spill',
  'construction',
  'sewage',
  'other'
];

const violationSchema = new mongoose.Schema(
  {
    title: {
      type: String,
      required: [true, 'Title is required'],
      trim: true,
      minlength: 5,
      maxlength: 120
    },
    description: {
      type: String,
      required: [true, 'Description is required'],
      trim: true,
      minlength: 20,
      maxlength: 5000
    },
    category: {
      type: String,
      required: [true, 'Category is required'],
      enum: categories
    },
    location: {
      type: {
        type: String,
        enum: ['Point'],
        required: true,
        default: 'Point'
      },
      coordinates: {
        type: [Number],
        required: true,
        validate: {
          validator: (coordinates) =>
            coordinates.length === 2 &&
            coordinates[0] >= -180 &&
            coordinates[0] <= 180 &&
            coordinates[1] >= -90 &&
            coordinates[1] <= 90,
          message: 'Location must be [longitude, latitude]'
        }
      }
    },
    address: {
      type: String,
      trim: true,
      maxlength: 300
    },
    observedAt: {
      type: Date,
      default: Date.now
    },
    evidence: {
      filename: String,
      originalName: String,
      mimetype: String,
      path: String
    },
    reportedBy: {
      type: mongoose.Schema.Types.ObjectId,
      ref: 'User',
      required: true
    }
  },
  { timestamps: true }
);

violationSchema.index({ location: '2dsphere' });
violationSchema.index({ reportedBy: 1, createdAt: -1 });

module.exports = mongoose.model('Violation', violationSchema);
module.exports.categories = categories;
