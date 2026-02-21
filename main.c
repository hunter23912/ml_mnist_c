#include <math.h>
#include <stdio.h>
#include <string.h>

#include "malloc/malloc.c"
#include "rand/rand.c"

/*
 * 本文件演示了一个简单的计算图框架，用于机器学习模型
 - math compute
 - find gradients
 - glue layer
 */

typedef struct {
  u32 rows, cols;
  // 行优先存储（Row-major），矩阵元素按行顺序排列。
  f32* data;
} matrix;

// ---------- 矩阵运算函数原型 ----------
// 创建、加载、复制、清零、填充、缩放等基础操作。
matrix* mat_create(mem_arena* arena, u32 rows, u32 cols);
matrix* mat_load(mem_arena* arena, u32 rows, u32 cols, const char* filename);
b32 mat_copy(matrix* dst, matrix* src);
void mat_clear(matrix* mat);
void mat_fill(matrix* mat, f32 x);
void mat_fill_rand(matrix* mat, f32 lower, f32 upper);
void mat_scale(matrix* mat, f32 scale);

f32 mat_sum(matrix* mat);
u64 mat_argmax(matrix* mat);
b32 mat_add(matrix* out, const matrix* a, const matrix* b);
b32 mat_sub(matrix* out, const matrix* a, const matrix* b);
b32 mat_mul(matrix* out, const matrix* a, const matrix* b, b8 zero_out, b8 transpose_a, b8 transpose_b);
b32 mat_relu(matrix* out, const matrix* in);

// 在计算图中，这些通常作为节点操作在前向传播时调用。
b32 mat_softmax(matrix* out, const matrix* in);
b32 mat_cross_entropy(matrix* out, const matrix* p, const matrix* q);

// 下面的函数是假设已经计算了前向输出后，用于反向传播计算梯度的辅助函数。
b32 mat_relu_add_grad(matrix* out, const matrix* in, const matrix* grad);
b32 mat_softmax_add_grad(matrix* out, const matrix* softmax_out, const matrix* grad);
b32 mat_cross_entropy_add_grad(matrix* p_grad, matrix* q_grad, const matrix* p, const matrix* q,
                               const matrix* grad);

typedef enum {
  MV_FLAG_NONE = 0,

  MV_FLAG_REQUIRES_GRAD = (1 << 0),   // 前向创建后是否需要在反向传播中计算梯度。
  MV_FLAG_PARAMETER = (1 << 1),       // 该变量是模型参数（权重、偏置等）。
  MV_FLAG_INPUT = (1 << 2),           // 数据层的输入。
  MV_FLAG_OUTPUT = (1 << 3),          // 模型的输出节点。
  MV_FLAG_DESIRED_OUTPUT = (1 << 4),  // 期望的输出（标签）。
  MV_FLAG_COST = (1 << 5),            // 损失值节点。
} model_var_flags;

// 枚举所有支持的操作类型，默认从0递增，每个 model_var 节点都会指明其操作，
// 使用 _MV_OP_UNARY_START 和 _MV_OP_BINARY_START 来辅助判断参数数量。
typedef enum {
  MV_OP_NULL = 0,  // 占位，没有操作
  MV_OP_CREATE,    // 手动创建的值节点（常数、变量）

  _MV_OP_UNARY_START,  // 一元操作开始标记

  MV_OP_RELU,     // ReLU 激活
  MV_OP_SOFTMAX,  // Softmax 激活

  _MV_OP_BINARY_START,  // 二元操作开始标记

  MV_OP_ADD,            // 加法
  MV_OP_SUB,            // 减法
  MV_OP_MATMUL,         // 矩阵乘法
  MV_OP_CROSS_ENTROPY,  // 交叉熵损失
} model_var_op;

#define MODEL_VAR_MAX_INPUTS 2
#define MV_NUM_INPUTS(op) ((op) < _MV_OP_UNARY_START ? 0 : ((op) < _MV_OP_BINARY_START ? 1 : 2))

// 计算图中的基本节点：model_var。
// 每个节点既可能是一个数据值，也可能是一个计算操作。
// 通过 op 和 inputs 字段可以在图中追溯前向计算路径。
typedef struct model_var {
  u32 index;  // 在 model_context 中的序号，用于数组索引或打印
  u32 flags;  // 属性标志集合，参考 model_var_flags

  matrix* val;   // 前向值（对于参数/中间结果）
  matrix* grad;  // 反向传播时累积的梯度，只有在需要时创建

  model_var_op op;              // 该节点执行的操作类型
  struct model_var* inputs[2];  // 指向输入节点，最多两个（加法、乘法等）
} model_var;

// 一个简单的程序表，用来保存多条计算指令（节点索引）。
// 后续可以用它来遍历执行前向或反向步骤。
typedef struct {
  model_var** vars;  // 指向 model_var 数组
  u32 size;          // 当前容量或长度
} model_program;

// 模型上下文：保存全图信息和一些特殊节点指针。
typedef struct {
  u32 num_vars;  // 已创建节点数量

  // 记录图中的关键变量，方便访问
  model_var* input;
  model_var* output;
  model_var* desired_output;
  model_var* cost;

  // 可以将前向和损失计算分开存储
  model_program forward_prog;
  model_program cost_prog;
} model_context;

typedef struct {
  matrix* train_images;
  matrix* train_labels;
  matrix* test_images;
  matrix* test_labels;

  u32 epochs;
  u32 batch_size;
  f32 learning_rate;
  mem_arena* arena;  // 用于训练过程中临时分配内存的 arena
} model_training_desc;

model_var* mv_create(mem_arena* arena, model_context* model, u32 rows, u32 cols, u32 flags);

model_var* mv_relu(mem_arena* arena, model_context* model, model_var* input, u32 flags);
model_var* mv_softmax(mem_arena* arena, model_context* model, model_var* input, u32 flags);

model_var* mv_add(mem_arena* arena, model_context* model, model_var* a, model_var* b, u32 flags);
model_var* mv_sub(mem_arena* arena, model_context* model, model_var* a, model_var* b, u32 flags);
model_var* mv_matmul(mem_arena* arena, model_context* model, model_var* a, model_var* b, u32 flags);
model_var* mv_cross_entropy(mem_arena* arena, model_context* model, model_var* p, model_var* q, u32 flags);

model_program model_prog_create(mem_arena* arena, model_context* model, model_var* out_var);
void model_prog_compute(model_program* prog);
void model_prog_compute_grads(model_program* prog);

model_context* model_create(mem_arena* arena);
void model_compile(mem_arena* arena, model_context* model);
void model_feedforward(model_context* model);
void model_train(model_context* model, const model_training_desc* training_desc);

// 简单打印 MNIST 手写数字的函数，仅用于测试数据加载是否正确。
// 将像素值转换为 ANSI 颜色块并输出到控制台。
void draw_mnist_digit(f32* data);
void create_mnist_model(mem_arena* arena, model_context* model);

int main(void) {
  mem_arena* perm_arena = arena_create(GiB(1), MiB(1));

  // 准备训练和测试数据：
  // MNIST 图像每个样本 28x28 像素，因此展平为 784 维向量。
  matrix* train_images = mat_load(perm_arena, 60000, 784, "train_images.mat");
  matrix* test_images = mat_load(perm_arena, 10000, 784, "test_images.mat");
  // 标签先创建为 10 列的矩阵，之后进行 one-hot 编码。
  matrix* train_labels = mat_create(perm_arena, 60000, 10);
  matrix* test_labels = mat_create(perm_arena, 10000, 10);

  {
    // 原始标签是单列的数字，0-9。
    matrix* train_labels_file = mat_load(perm_arena, 60000, 1, "train_labels.mat");
    matrix* test_labels_file = mat_load(perm_arena, 10000, 1, "test_labels.mat");

    // 将标签转换为 one-hot 编码，方便后续计算交叉熵。
    for (u32 i = 0; i < 60000; i++) {
      u32 num = train_labels_file->data[i];
      train_labels->data[i * 10 + num] = 1.0f;
    }

    for (u32 i = 0; i < 10000; i++) {
      u32 num = test_labels_file->data[i];
      test_labels->data[i * 10 + num] = 1.0f;
    }
  }

  // 画出第一幅训练图像，验证数据正确性。
  draw_mnist_digit(train_images->data);

  // 打印前十个 one-hot 标签，观察是否正确生成。
  for (u32 i = 0; i < 10; i++) {
    printf("%.0f ", test_labels->data[i]);
  }
  printf("\n\n");

  model_context* model = model_create(perm_arena);
  create_mnist_model(perm_arena, model);
  model_compile(perm_arena, model);

  memcpy(model->input->val->data, train_images->data, sizeof(f32) * 784);
  model_feedforward(model);

  printf("pre-training output: ");
  for (u32 i = 0; i < 10; i++) {
    printf("%.2f ", model->output->val->data[i]);
  }
  printf("\n");

  model_training_desc training_desc = {
      .train_images = train_images,
      .train_labels = train_labels,
      .test_images = test_images,
      .test_labels = test_labels,

      .epochs = 3,
      .batch_size = 50,
      .learning_rate = 0.01f,
      .arena = perm_arena,  // 训练过程中使用同一个 arena，避免频繁创建销毁。
  };
  model_train(model, &training_desc);

  memcpy(model->input->val->data, test_images->data, sizeof(f32) * 784);
  model_feedforward(model);
  printf("post-training output: ");
  for (u32 i = 0; i < 10; i++) {
    printf("%.2f ", model->output->val->data[i]);
  }
  printf("\n\n");

  arena_destroy(perm_arena);

  return 0;
}

void draw_mnist_digit(f32* data) {
  /*
   * 打印 MNIST 数字，使用 ANSI 转义码设置前景色，数值越大颜色越亮。
   * 这是一个辅助演示函数，与计算图无关，仅用于可视化数据。
   */
  for (u32 y = 0; y < 28; y++) {
    for (u32 x = 0; x < 28; x++) {
      f32 num = data[x + y * 28];
      u32 col = 232 + (u32)(num * 24);
      printf("\x1b[38;5;%um\u2588\u2588", col);
    }
    printf("\n");
  }
  printf("\x1b[0m");
}

void create_mnist_model(mem_arena* arena, model_context* model) {
  model_var* input = mv_create(arena, model, 784, 1, MV_FLAG_INPUT);

  // 构建一个简单的三层全连接网络，隐藏层使用 ReLU 激活，输出层使用 Softmax。
  model_var* W0 = mv_create(arena, model, 16, 784, MV_FLAG_REQUIRES_GRAD | MV_FLAG_PARAMETER);
  model_var* W1 = mv_create(arena, model, 16, 16, MV_FLAG_REQUIRES_GRAD | MV_FLAG_PARAMETER);
  model_var* W2 = mv_create(arena, model, 10, 16, MV_FLAG_REQUIRES_GRAD | MV_FLAG_PARAMETER);

  f32 bound0 = sqrtf(6.0f / (784 + 16));
  f32 bound1 = sqrtf(6.0f / (16 + 16));
  f32 bound2 = sqrtf(6.0f / (16 + 10));
  mat_fill_rand(W0->val, -bound0, bound0);
  mat_fill_rand(W1->val, -bound1, bound1);
  mat_fill_rand(W2->val, -bound2, bound2);

  // 偏置项，虽然在简单模型中可以不使用，但这里为了演示更完整的计算图而添加。
  model_var* b0 = mv_create(arena, model, 16, 1, MV_FLAG_REQUIRES_GRAD | MV_FLAG_PARAMETER);
  model_var* b1 = mv_create(arena, model, 16, 1, MV_FLAG_REQUIRES_GRAD | MV_FLAG_PARAMETER);
  model_var* b2 = mv_create(arena, model, 10, 1, MV_FLAG_REQUIRES_GRAD | MV_FLAG_PARAMETER);

  // 输入层到隐藏层的线性变换和 ReLU 激活，输出 a0 = ReLU(W0 * input + b0)。
  model_var* z0_a = mv_matmul(arena, model, W0, input, 0);
  model_var* z0_b = mv_add(arena, model, z0_a, b0, 0);
  model_var* a0 = mv_relu(arena, model, z0_b, 0);

  // 隐藏层使用残差连接，输出 a1 = ReLU(W1 * a0 + b1) + a0，这样可以缓解梯度消失问题。
  model_var* z1_a = mv_matmul(arena, model, W1, a0, 0);
  model_var* z1_b = mv_add(arena, model, z1_a, b1, 0);
  model_var* z1_c = mv_relu(arena, model, z1_b, 0);
  model_var* a1 = mv_add(arena, model, a0, z1_c, 0);

  // 输出层不使用激活函数，直接计算线性变换后输入交叉熵损失。
  model_var* z2_a = mv_matmul(arena, model, W2, a1, 0);
  model_var* z2_b = mv_add(arena, model, z2_a, b2, 0);
  model_var* output = mv_softmax(arena, model, z2_b, MV_FLAG_OUTPUT);

  model_var* y = mv_create(arena, model, 10, 1, MV_FLAG_DESIRED_OUTPUT);  // 标签输入

  model_var* cost = mv_cross_entropy(arena, model, y, output, MV_FLAG_COST);  // 交叉熵损失
}

// 在给定的内存池中创建一个新的矩阵结构，分配行列和数据数组。
// 这里使用 arena 分配以简化内存管理，创建后不需要逐个 free。
matrix* mat_create(mem_arena* arena, u32 rows, u32 cols) {
  matrix* mat = PUSH_STRUCT(arena, matrix);

  mat->rows = rows;
  mat->cols = cols;
  mat->data = PUSH_ARRAY(arena, f32, (u64)rows * cols);

  return mat;
}

// 从二进制文件中读取矩阵数据。
// 文件通常是提前保存好的浮点数组，例如 MATLAB 导出的 .mat 文件。
// 这里不做格式检查，只简单地按行读取一定数量的数据。
matrix* mat_load(mem_arena* arena, u32 rows, u32 cols, const char* filename) {
  matrix* mat = mat_create(arena, rows, cols);
  FILE* f = NULL;
  errno_t err = fopen_s(&f, filename, "rb");
  if (err != 0) {
    fprintf(stderr, "Failed to open file: %s\n", filename);
    return NULL;
  }

  fseek(f, 0, SEEK_END);
  u64 size = ftell(f);
  fseek(f, 0, SEEK_SET);

  size = MIN(size, sizeof(f32) * rows * cols);

  fread(mat->data, 1, size, f);

  fclose(f);

  return mat;
}

// 复制矩阵内容，要求目标与源具有相同的形状。
// 这在构建计算图时可以用于初始化或保存中间结果。
b32 mat_copy(matrix* dst, matrix* src) {
  if (dst->rows != src->rows || dst->cols != src->cols) {
    return false;
  }

  memcpy(dst->data, src->data, sizeof(f32) * (u64)dst->rows * dst->cols);

  return true;
}

// 将矩阵元素全部置为零。
void mat_clear(matrix* mat) { memset(mat->data, 0, sizeof(f32) * (u64)mat->rows * mat->cols); }

// 用常数 x 填充整个矩阵。常用于初始化权重或创建常量张量。
void mat_fill(matrix* mat, f32 x) {
  u64 size = (u64)mat->rows * mat->cols;

  for (u64 i = 0; i < size; i++) {
    mat->data[i] = x;
  }
}

void mat_fill_rand(matrix* mat, f32 lower, f32 upper) {
  u64 size = (u64)mat->rows * mat->cols;

  for (u64 i = 0; i < size; i++) {
    mat->data[i] = prng_randf() * (upper - lower) + lower;
  }
}

// 对矩阵中的每个元素乘以缩放因子。
// 在 softmax 实现或反向传播中常用。
void mat_scale(matrix* mat, f32 scale) {
  u64 size = (u64)mat->rows * mat->cols;

  for (u64 i = 0; i < size; i++) {
    mat->data[i] *= scale;
  }
}

// 计算矩阵所有元素的总和，简单的归约操作。
f32 mat_sum(matrix* mat) {
  u64 size = (u64)mat->rows * mat->cols;

  f32 sum = 0.0f;
  for (u64 i = 0; i < size; i++) {
    sum += mat->data[i];
  }
  return sum;
}

u64 mat_argmax(matrix* mat) {
  u64 size = (u64)mat->rows * mat->cols;

  u64 max_idx = 0;
  for (u64 i = 0; i < size; i++) {
    if (mat->data[i] > mat->data[max_idx]) {
      max_idx = (u32)i;
    }
  }
  return max_idx;
}

// 元素级加法。验证输入和输出形状之后对每个元素求和。
b32 mat_add(matrix* out, const matrix* a, const matrix* b) {
  if (a->rows != b->rows || a->cols != b->cols) {
    return false;
  }
  if (out->rows != a->rows || out->cols != a->cols) {
    return false;
  }

  u64 size = (u64)out->rows * out->cols;
  for (u64 i = 0; i < size; i++) {
    out->data[i] = a->data[i] + b->data[i];
  }

  return true;
}

// 元素级减法。在反向传播时经常需要计算 a - b 或梯度。
b32 mat_sub(matrix* out, const matrix* a, const matrix* b) {
  if (a->rows != b->rows || a->cols != b->cols) {
    return false;
  }
  if (out->rows != a->rows || out->cols != a->cols) {
    return false;
  }

  u64 size = (u64)out->rows * out->cols;
  for (u64 i = 0; i < size; i++) {
    out->data[i] = a->data[i] - b->data[i];
  }

  return true;
}

// 矩阵乘法的四个变体，根据是否转置 a/b 分别实现。
// nn 表示都不转置。
void _mat_mul_nn(matrix* out, const matrix* a, const matrix* b) {
  for (u64 i = 0; i < out->rows; i++) {
    for (u64 k = 0; k < a->cols; k++) {
      for (u64 j = 0; j < out->cols; j++) {
        out->data[j + i * out->cols] += a->data[k + i * a->cols] * b->data[j + k * b->cols];
      }
    }
  }
}

// a 不转置，b 转置 的情况（nt）。
void _mat_mul_nt(matrix* out, const matrix* a, const matrix* b) {
  for (u64 i = 0; i < out->rows; i++) {
    for (u64 j = 0; j < out->cols; j++) {
      for (u64 k = 0; k < a->cols; k++) {
        out->data[j + i * out->cols] += a->data[k + i * a->cols] * b->data[k + j * b->cols];
      }
    }
  }
}

// a 转置，b 不转置 的情况（tn）。
void _mat_mul_tn(matrix* out, const matrix* a, const matrix* b) {
  for (u64 k = 0; k < a->rows; k++) {
    for (u64 i = 0; i < out->rows; i++) {
      for (u64 j = 0; j < out->cols; j++) {
        out->data[j + i * out->cols] += a->data[i + k * a->cols] * b->data[j + k * b->cols];
      }
    }
  }
}

// a 和 b 都转置 的情况（tt）。
void _mat_mul_tt(matrix* out, const matrix* a, const matrix* b) {
  for (u64 i = 0; i < out->rows; i++) {
    for (u64 j = 0; j < out->cols; j++) {
      for (u64 k = 0; k < a->rows; k++) {
        out->data[j + i * out->cols] += a->data[i + k * a->cols] * b->data[k + j * b->cols];
      }
    }
  }
}

// 通用矩阵乘法，支持对输入进行转置。
// zero_out 为真时会先清空输出矩阵（在累加场景有用）。
// 本函数内部根据转置标志分派给不同的实现。
b32 mat_mul(matrix* out, const matrix* a, const matrix* b, b8 zero_out, b8 transpose_a, b8 transpose_b) {
  u32 a_rows = transpose_a ? a->cols : a->rows;
  u32 a_cols = transpose_a ? a->rows : a->cols;
  u32 b_rows = transpose_b ? b->cols : b->rows;
  u32 b_cols = transpose_b ? b->rows : b->cols;

  if (a_cols != b_rows) {
    return false;
  }
  if (out->rows != a_rows || out->cols != b_cols) {
    return false;
  }

  if (zero_out) {
    mat_clear(out);
  }

  u32 transpose = (transpose_a << 1) | transpose_b;
  switch (transpose) {
    case 0b00: {
      _mat_mul_nn(out, a, b);
    } break;
    case 0b01: {
      _mat_mul_nt(out, a, b);
    } break;
    case 0b10: {
      _mat_mul_tn(out, a, b);
    } break;
    case 0b11: {
      _mat_mul_tt(out, a, b);
    } break;
  }

  return true;
}

// ReLU 激活函数的前向实现：
// 对输入矩阵的每个元素取 max(0, x)，这是最常用的非线性变换之一。
// 如果输出形状与输入不匹配则返回 false。
b32 mat_relu(matrix* out, const matrix* in) {
  if (out->rows != in->rows || out->cols != in->cols) {
    return false;
  }

  u64 size = (u64)out->rows * out->cols;

  for (u64 i = 0; i < size; i++) {
    out->data[i] = MAX(0, in->data[i]);
  }
  return true;
}

// Softmax 前向实现：将每个元素指数化后除以总和，
// 得到一组和为 1 的概率分布，通常用于分类的输出层。
b32 mat_softmax(matrix* out, const matrix* in) {
  if (out->rows != in->rows || out->cols != in->cols) {
    return false;
  }

  u64 size = (u64)out->rows * out->cols;

  f32 sum = 0.0f;
  for (u64 i = 0; i < size; i++) {
    out->data[i] = expf(in->data[i]);
    sum += out->data[i];
  }

  mat_scale(out, 1.0f / sum);
  return true;
}

b32 mat_cross_entropy(matrix* out, const matrix* p, const matrix* q) {
  // p is the true distribution, q is the predicted distribution
  if (p->rows != q->rows || p->cols != q->cols) {
    return false;
  }
  if (out->rows != p->rows || out->cols != p->cols) {
    return false;
  }

  u64 size = (u64)out->rows * out->cols;
  for (u64 i = 0; i < size; i++) {
    out->data[i] = p->data[i] == 0.0f ? 0.0f : -p->data[i] * logf(q->data[i]);
  }

  return true;
}

b32 mat_relu_add_grad(matrix* out, const matrix* in, const matrix* grad) {
  if (out->rows != in->rows || out->cols != in->cols) {
    return false;
  }
  if (out->rows != grad->rows || out->cols != grad->cols) {
    return false;
  }

  u64 size = (u64)out->rows * out->cols;
  for (u64 i = 0; i < size; i++) {
    out->data[i] += in->data[i] > 0.0f ? grad->data[i] : 0.0f;
  }
  return true;
}

b32 mat_softmax_add_grad(matrix* out, const matrix* softmax_out, const matrix* grad) {
  if (softmax_out->rows != 1 && softmax_out->cols != 1) {
    return false;
  }

  mem_arena_temp scratch = arena_scratch_get(NULL, 0);

  u32 size = MAX(softmax_out->rows, softmax_out->cols);
  matrix* jacobian = mat_create(scratch.arena, size, size);

  for (u32 i = 0; i < size; i++) {
    for (u32 j = 0; j < size; j++) {
      jacobian->data[j + i * size] = softmax_out->data[i] * ((i == j) - softmax_out->data[j]);
    }
  }

  mat_mul(out, jacobian, grad, 0, 0, 0);

  arena_scratch_release(scratch);

  return true;
}

b32 mat_cross_entropy_add_grad(matrix* p_grad, matrix* q_grad, const matrix* p, const matrix* q,
                               const matrix* grad) {
  if (p->rows != q->rows || p->cols != q->cols) {
    return false;
  }

  u64 size = (u64)p->rows * p->cols;

  if (p_grad != NULL) {
    if (p_grad->rows != p->rows || p_grad->cols != p->cols) {
      return false;
    }

    for (u64 i = 0; i < size; i++) {
      p_grad->data[i] += -logf(q->data[i]) * grad->data[i];
    }
  }

  if (q_grad != NULL) {
    if (q_grad->rows != q->rows || q_grad->cols != q->cols) {
      return false;
    }

    for (u64 i = 0; i < size; i++) {
      q_grad->data[i] += -p->data[i] / q->data[i] * grad->data[i];
    }
  }

  return true;
}

// 创建一个新的模型变量节点。
// 所有节点都通过 mem_arena 统一分配，保证内存简单易释放。
// rows、cols 定义节点存储的矩阵形状，flags 指定属性。
model_var* mv_create(mem_arena* arena, model_context* model, u32 rows, u32 cols, u32 flags) {
  model_var* out = PUSH_STRUCT(arena, model_var);

  // 分配索引并设置标志
  out->index = model->num_vars++;
  out->flags = flags;
  out->op = MV_OP_CREATE;                    // 标记为创建操作
  out->val = mat_create(arena, rows, cols);  // 为值分配空间
  if (flags & MV_FLAG_REQUIRES_GRAD) {
    // 只有需要梯度的变量才分配 grad 矩阵
    out->grad = mat_create(arena, rows, cols);
  }

  // 根据flags记录特殊节点，方便模型上下文使用
  if (flags & MV_FLAG_INPUT) {
    model->input = out;
  }
  if (flags & MV_FLAG_OUTPUT) {
    model->output = out;
  }
  if (flags & MV_FLAG_DESIRED_OUTPUT) {
    model->desired_output = out;
  }
  if (flags & MV_FLAG_COST) {
    model->cost = out;
  }

  return out;
}

// 通用一元操作的构建器。比如 ReLU、Softmax
// 如果输入节点需要梯度，则输出也必须设置 REQUIRES_GRAD，以便反向传播。
model_var* _mv_unary_impl(mem_arena* arena, model_context* model, model_var* input, u32 rows, u32 cols,
                          u32 flags, model_var_op op) {
  if (input->flags & MV_FLAG_REQUIRES_GRAD) {
    flags |= MV_FLAG_REQUIRES_GRAD;
  }

  model_var* out = mv_create(arena, model, rows, cols, flags);

  out->op = op;
  out->inputs[0] = input;  // 指定单个输入

  return out;
}

// 通用二元操作构建器，例如加法、矩阵乘法、交叉熵等。
// 同样，如果任一输入需要梯度，则输出也要设置 REQUIRES_GRAD。
model_var* _mv_binary_impl(mem_arena* arena, model_context* model, model_var* a, model_var* b, u32 rows,
                           u32 cols, u32 flags, model_var_op op) {
  if ((a->flags & MV_FLAG_REQUIRES_GRAD) || (b->flags & MV_FLAG_REQUIRES_GRAD)) {
    flags |= MV_FLAG_REQUIRES_GRAD;
  }

  model_var* out = mv_create(arena, model, rows, cols, flags);

  out->op = op;
  out->inputs[0] = a;
  out->inputs[1] = b;

  return out;
}

// ReLU 激活节点，在前向传播时对输入进行非线性变换。
// 参数 flags 可携带梯度需求或其他属性。
model_var* mv_relu(mem_arena* arena, model_context* model, model_var* input, u32 flags) {
  return _mv_unary_impl(arena, model, input, input->val->rows, input->val->cols, flags, MV_OP_RELU);
}

// Softmax 激活节点，通常用于分类输出层。
model_var* mv_softmax(mem_arena* arena, model_context* model, model_var* input, u32 flags) {
  return _mv_unary_impl(arena, model, input, input->val->rows, input->val->cols, flags, MV_OP_SOFTMAX);
}

// 对应 a + b 运算，要求形状一致。
model_var* mv_add(mem_arena* arena, model_context* model, model_var* a, model_var* b, u32 flags) {
  if (a->val->rows != b->val->rows || a->val->cols != b->val->cols) {
    return NULL;  // 形状不匹配返回 NULL
  }
  return _mv_binary_impl(arena, model, a, b, a->val->rows, a->val->cols, flags, MV_OP_ADD);
}

// 对应 a - b 运算。
model_var* mv_sub(mem_arena* arena, model_context* model, model_var* a, model_var* b, u32 flags) {
  if (a->val->rows != b->val->rows || a->val->cols != b->val->cols) {
    return NULL;
  }
  return _mv_binary_impl(arena, model, a, b, a->val->rows, a->val->cols, flags, MV_OP_SUB);
}

// 矩阵乘法节点，支持前向乘积。要求 a.cols == b.rows。
model_var* mv_matmul(mem_arena* arena, model_context* model, model_var* a, model_var* b, u32 flags) {
  if (a->val->cols != b->val->rows) {
    return NULL;
  }
  return _mv_binary_impl(arena, model, a, b, a->val->rows, b->val->cols, flags, MV_OP_MATMUL);
}

// 交叉熵损失节点，p 是真实分布，q 是预测分布。
model_var* mv_cross_entropy(mem_arena* arena, model_context* model, model_var* p, model_var* q, u32 flags) {
  if (p->val->rows != q->val->rows || p->val->cols != q->val->cols) {
    return NULL;
  }

  return _mv_binary_impl(arena, model, p, q, p->val->rows, p->val->cols, flags, MV_OP_CROSS_ENTROPY);
}

model_program model_prog_create(mem_arena* arena, model_context* model, model_var* out_var) {
  mem_arena_temp scratch = arena_scratch_get(&arena, 1);

  b8* visited = PUSH_ARRAY(scratch.arena, b8, model->num_vars);

  u32 stack_size = 0;
  u32 out_size = 0;
  model_var** stack = PUSH_ARRAY(scratch.arena, model_var*, model->num_vars);
  model_var** out = PUSH_ARRAY(scratch.arena, model_var*, model->num_vars);

  stack[stack_size++] = out_var;

  while (stack_size > 0) {
    model_var* cur = stack[--stack_size];

    if (cur->index >= model->num_vars) {
      continue;
    }

    if (visited[cur->index]) {
      if (out_size < model->num_vars) {
        out[out_size++] = cur;
      }
      continue;
    }

    visited[cur->index] = true;

    if (stack_size < model->num_vars) {
      stack[stack_size++] = cur;
    }

    u32 num_inputs = MV_NUM_INPUTS(cur->op);
    for (u32 i = 0; i < num_inputs; i++) {
      model_var* input = cur->inputs[i];

      if (input->index >= model->num_vars || visited[input->index]) {
        continue;
      }

      // 删除当前输入在栈中的位置，避免重复访问。
      for (u32 j = 0; j < stack_size; j++) {
        if (stack[j] == input) {
          for (u32 k = j; k < stack_size - 1; k++) {
            stack[k] = stack[k + 1];
          }
          stack_size--;
        }
      }

      if (stack_size < model->num_vars) {
        stack[stack_size++] = input;
      }
    }
  }

  model_program prog = {.size = out_size, .vars = PUSH_ARRAY_NZ(arena, model_var*, out_size)};

  memcpy(prog.vars, out, sizeof(model_var*) * out_size);

  arena_scratch_release(scratch);

  return prog;
}

void model_prog_compute(model_program* prog) {
  for (u32 i = 0; i < prog->size; i++) {
    model_var* cur = prog->vars[i];

    model_var* a = cur->inputs[0];
    model_var* b = cur->inputs[1];

    switch (cur->op) {
      case MV_OP_NULL:
      case MV_OP_CREATE:
      case _MV_OP_UNARY_START:
        break;
      case MV_OP_RELU: {
        mat_relu(cur->val, a->val);
      } break;
      case MV_OP_SOFTMAX: {
        mat_softmax(cur->val, a->val);
      } break;
      case _MV_OP_BINARY_START:
        break;
      case MV_OP_ADD: {
        mat_add(cur->val, a->val, b->val);
      } break;
      case MV_OP_SUB: {
        mat_sub(cur->val, a->val, b->val);
      } break;
      case MV_OP_MATMUL: {
        mat_mul(cur->val, a->val, b->val, 1, 0, 0);
      } break;
      case MV_OP_CROSS_ENTROPY: {
        mat_cross_entropy(cur->val, a->val, b->val);
      } break;
    }
  }
}

// 反向传播计算梯度的函数。遍历计算图中的节点，根据操作类型调用对应的梯度计算函数。
void model_prog_compute_grads(model_program* prog) {
  for (u32 i = 0; i < prog->size; i++) {
    model_var* cur = prog->vars[i];

    // 需要梯度的节点才会在前向传播时分配 grad 矩阵。
    if ((cur->flags & MV_FLAG_REQUIRES_GRAD) != MV_FLAG_REQUIRES_GRAD) {
      continue;
    }
    // 反向传播时，参数节点不需要继续计算梯度，因为它们的梯度已经累积在 grad 矩阵中。
    if (cur->flags & MV_FLAG_PARAMETER) {
      continue;
    }

    mat_clear(cur->grad);
  }

  mat_fill(prog->vars[prog->size - 1]->grad, 1.0f);

  for (i64 i = (i64)prog->size - 1; i >= 0; i--) {
    model_var* cur = prog->vars[i];

    if ((cur->flags & MV_FLAG_REQUIRES_GRAD) == 0) {
      continue;
    }

    model_var* a = cur->inputs[0];
    model_var* b = cur->inputs[1];

    u32 num_inputs = MV_NUM_INPUTS(cur->op);

    if (num_inputs == 1 && (a->flags & MV_FLAG_REQUIRES_GRAD) != MV_FLAG_REQUIRES_GRAD) {
      continue;
    }

    if (num_inputs == 2 && (a->flags & MV_FLAG_REQUIRES_GRAD) != MV_FLAG_REQUIRES_GRAD &&
        (b->flags & MV_FLAG_REQUIRES_GRAD) != MV_FLAG_REQUIRES_GRAD) {
      continue;
    }

    switch (cur->op) {
      case MV_OP_NULL:
      case MV_OP_CREATE:
      case _MV_OP_UNARY_START:
        break;
      case MV_OP_RELU: {
        mat_relu_add_grad(a->grad, a->val, cur->grad);
      } break;
      case MV_OP_SOFTMAX: {
        mat_softmax_add_grad(a->grad, cur->val, cur->grad);
      } break;
      case _MV_OP_BINARY_START:
        break;
      case MV_OP_ADD: {
        if (a->flags & MV_FLAG_REQUIRES_GRAD) {
          mat_add(a->grad, a->grad, cur->grad);
        }
        if (b->flags & MV_FLAG_REQUIRES_GRAD) {
          mat_add(b->grad, b->grad, cur->grad);
        }
      } break;
      case MV_OP_SUB: {
        if (a->flags & MV_FLAG_REQUIRES_GRAD) {
          mat_add(a->grad, a->grad, cur->grad);
        }
        if (b->flags & MV_FLAG_REQUIRES_GRAD) {  // 注意：对于减法，b 的梯度应该是负的。
          mat_sub(b->grad, b->grad, cur->grad);
        }
      } break;
      case MV_OP_MATMUL: {
        if (a->flags & MV_FLAG_REQUIRES_GRAD) {
          mat_mul(a->grad, cur->grad, b->val, 0, 0, 1);
        }
        if (b->flags & MV_FLAG_REQUIRES_GRAD) {
          mat_mul(b->grad, a->val, cur->grad, 0, 1, 0);
        }
      } break;
      case MV_OP_CROSS_ENTROPY: {
        model_var *p = a, *q = b;
        mat_cross_entropy_add_grad(p->grad, q->grad, p->val, q->val, cur->grad);
      } break;
    }
  }
}

model_context* model_create(mem_arena* arena) {
  model_context* model = PUSH_STRUCT(arena, model_context);

  return model;
}

void model_compile(mem_arena* arena, model_context* model) {
  if (model->output != NULL) {
    model->forward_prog = model_prog_create(arena, model, model->output);
  }

  if (model->cost != NULL) {
    model->cost_prog = model_prog_create(arena, model, model->cost);
  }
}

void model_feedforward(model_context* model) { model_prog_compute(&model->forward_prog); }

void model_train(model_context* model, const model_training_desc* training_desc) {
  matrix* train_images = training_desc->train_images;
  matrix* train_labels = training_desc->train_labels;
  matrix* test_images = training_desc->test_images;
  matrix* test_labels = training_desc->test_labels;

  u32 num_examples = train_images->rows;
  u32 input_size = train_images->cols;
  u32 output_size = train_labels->cols;
  u32 num_tests = test_images->rows;

  u32 num_batches = num_examples / training_desc->batch_size;

  // scratch arena still used for temporary buffers inside gradient routines,
  // but training_order must live across those calls. allocate on heap to avoid
  // corruption.
  mem_arena_temp scratch = arena_scratch_get(NULL, 0);

  // u32* training_order = (u32*)malloc(sizeof(u32) * num_examples);
  // u32* training_order = PUSH_ARRAY_NZ(training_desc->arena, u32, num_examples);
  u32* training_order = PUSH_ARRAY_NZ(training_desc->arena, u32, num_examples);

  for (u32 i = 0; i < num_examples; i++) {
    training_order[i] = i;
  }

  for (u32 epoch = 0; epoch < training_desc->epochs; epoch++) {
    for (u32 i = 0; i < num_examples; i++) {
      u32 a = prng_rand() % num_examples;
      u32 b = prng_rand() % num_examples;

      u32 tmp = training_order[b];
      training_order[b] = training_order[a];
      training_order[a] = tmp;
    }

    for (u32 batch = 0; batch < num_batches; batch++) {
      for (u32 i = 0; i < model->cost_prog.size; i++) {
        model_var* cur = model->cost_prog.vars[i];

        if (cur->flags & MV_FLAG_PARAMETER) {
          mat_clear(cur->grad);
        }
      }

      f32 avg_cost = 0.0f;
      for (u32 i = 0; i < training_desc->batch_size; i++) {
        u32 order_index = batch * training_desc->batch_size + i;
        // if (order_index >= num_examples) {
        //   fprintf(stderr, "ERROR: order_index %u >= num_examples %u\n", order_index, num_examples);
        //   exit(1);
        // }
        u32 index = training_order[order_index];
        // if (index >= num_examples) {
        //   fprintf(stderr, "ERROR: sampled index %u out of bounds (num_examples=%u)\n", index,
        //   num_examples); exit(1);
        // }
        memcpy(model->input->val->data, train_images->data + index * input_size, sizeof(f32) * input_size);

        memcpy(model->desired_output->val->data, train_labels->data + index * output_size,
               sizeof(f32) * output_size);

        model_prog_compute(&model->cost_prog);
        model_prog_compute_grads(&model->cost_prog);

        avg_cost += mat_sum(model->cost->val);
      }
      avg_cost /= (f32)training_desc->batch_size;

      for (u32 i = 0; i < model->cost_prog.size; i++) {
        model_var* cur = model->cost_prog.vars[i];

        if ((cur->flags & MV_FLAG_PARAMETER) != MV_FLAG_PARAMETER) {
          continue;
        }

        mat_scale(cur->grad, training_desc->learning_rate / training_desc->batch_size);
        mat_sub(cur->val, cur->val, cur->grad);
      }

      printf("Epoch %2d / %2d, Batch %4d / %4d, Average Cost: %.4f\r", epoch + 1, training_desc->epochs,
             batch + 1, num_batches, avg_cost);
      fflush(stdout);
    }
    printf("\n");

    // 评估模型在测试集上的性能，计算正确率和平均损失。
    u32 num_correct = 0;
    f32 avg_cost = 0;
    for (u32 i = 0; i < num_tests; i++) {
      memcpy(model->input->val->data, test_images->data + i * input_size, sizeof(f32) * input_size);
      memcpy(model->desired_output->val->data, test_labels->data + i * output_size,
             sizeof(f32) * output_size);

      model_prog_compute(&model->cost_prog);

      avg_cost += mat_sum(model->cost->val);
      num_correct += mat_argmax(model->output->val) == mat_argmax(model->desired_output->val);
    }

    avg_cost /= (f32)num_tests;
    printf("Test Completed. Accuracy: %5d / %5d (%.1f%%), Average Cost: %.4f\n", num_correct, num_tests,
           (f32)num_correct / num_tests * 100.0f, avg_cost);
  }

  arena_scratch_release(scratch);
}