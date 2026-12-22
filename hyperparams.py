from absl import flags, app

# encoder
flags.DEFINE_integer('num_encode_layers', default=1,  help='number of layers')
#flags.DEFINE_integer('hidden_dim', default=1,  help='hidden dimension')

# dense decoder
#flags.DEFINE_boolean('dense_decoder', default=False, help='Implement dense decoder')
flags.DEFINE_multi_integer('layer_dims', default=[14,4,1],  help='hidden dimension in the dense decoder')

# data
flags.DEFINE_integer('modes',default=1,  help='number of modes')
flags.DEFINE_integer('shots', default=1000,help='number of measurement shots = M')

# training
flags.DEFINE_integer('epochs', default=900, help='number of epochs')
flags.DEFINE_integer('batch_size', default=0, help='size of the minibatches; 0 = full batch (whole training set)')
flags.DEFINE_float('learning_rate', default=1e-2,help='learning rate of the adam optimizer')
flags.DEFINE_boolean('reduce_on_plateau', default=False,help='use scheduler that reduces the learning rate on a plateau')

FLAGS = flags.FLAGS
app.parse_flags_with_usage(['.'])