// needs the gateway on localhost:50051
#include <atomic>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

#include <gtest/gtest.h>
#include "absl/synchronization/notification.h"
#include "main/inc/grpc_transport.h"

namespace
{
    constexpr char kGateway[] = "localhost:50051";

    absl::StatusOr<std::vector<Tensor>> RunSync(Transport &transport, int device, uint64_t seq,
                                                absl::string_view module,
                                                absl::Span<const TensorView> inputs)
    {
        absl::Notification done;
        absl::StatusOr<std::vector<Tensor>> result;
        transport.Execute(device, seq, module, inputs,
                          [&](absl::StatusOr<std::vector<Tensor>> r)
                          {
                              result = std::move(r);
                              done.Notify();
                          });
        done.WaitForNotification();
        return result;
    }

    TensorView S32View(const std::vector<int32_t> &x, const std::vector<int64_t> &dims)
    {
        return TensorView{"s32", dims,
                          absl::MakeConstSpan(reinterpret_cast<const uint8_t *>(x.data()),
                                              x.size() * sizeof(int32_t))};
    }

    std::vector<int32_t> S32Values(const Tensor &t)
    {
        std::vector<int32_t> v(t.data.size() / sizeof(int32_t));
        std::memcpy(v.data(), t.data.data(), t.data.size());
        return v;
    }

    TEST(GrpcTransportTest, ListDevicesReportsComponents)
    {
        GrpcTransport transport(kGateway);
        auto devices = transport.ListDevices();
        ASSERT_TRUE(devices.ok()) << devices.status();
        ASSERT_EQ(devices->size(), 4u);
        EXPECT_EQ((*devices)[0].id, 4);
        EXPECT_EQ((*devices)[0].kind, "alphafold");
        EXPECT_EQ((*devices)[1].id, 5);
        EXPECT_EQ((*devices)[1].kind, "ripple_adder");
        EXPECT_EQ((*devices)[1].modules, std::vector<std::string>{"jit_add"});
        EXPECT_EQ((*devices)[2].kind, "ripple_subtractor");
        EXPECT_EQ((*devices)[3].kind, "array_multiplier");
    }

    TEST(GrpcTransportTest, RippleAdderWrapsInt32)
    {
        GrpcTransport transport(kGateway);
        std::vector<int32_t> a = {2147483647, -2147483648, -1, 20};
        std::vector<int32_t> b = {1, -1, 1, 22};
        std::vector<int64_t> dims = {4};
        TensorView in[] = {S32View(a, dims), S32View(b, dims)};
        auto sum = RunSync(transport, /*device=*/5, /*seq=*/0, "jit_add", in);
        ASSERT_TRUE(sum.ok()) << sum.status();
        ASSERT_EQ(sum->size(), 1u);
        EXPECT_EQ((*sum)[0].dtype, "s32");
        EXPECT_EQ(S32Values((*sum)[0]), (std::vector<int32_t>{-2147483648, 2147483647, 0, 42}));
    }

    TEST(GrpcTransportTest, RoutesToEachDevice)
    {
        GrpcTransport transport(kGateway);
        std::vector<int32_t> a = {7, -3, 65536};
        std::vector<int32_t> b = {2, 4, 65536};
        std::vector<int64_t> dims = {3};
        TensorView in[] = {S32View(a, dims), S32View(b, dims)};

        auto diff = RunSync(transport, /*device=*/6, /*seq=*/0, "jit_subtract", in);
        ASSERT_TRUE(diff.ok()) << diff.status();
        EXPECT_EQ((*diff)[0].dims, dims);
        EXPECT_EQ(S32Values((*diff)[0]), (std::vector<int32_t>{5, -7, 0}));

        auto product = RunSync(transport, /*device=*/7, /*seq=*/0, "jit_multiply", in);
        ASSERT_TRUE(product.ok()) << product.status();
        EXPECT_EQ(S32Values((*product)[0]), (std::vector<int32_t>{14, -12, 0}));
    }

    TEST(GrpcTransportTest, ConcurrentCallsAcrossDevices)
    {
        GrpcTransport transport(kGateway);
        std::vector<int32_t> x = {1};
        std::vector<int64_t> dims = {1};
        TensorView in[] = {S32View(x, dims), S32View(x, dims)};

        constexpr int kCalls = 8;
        absl::Notification all_done;
        std::atomic<int> remaining{kCalls};
        std::atomic<int> failures{0};
        for (int i = 0; i < kCalls; ++i)
        {
            const bool add = i % 2 == 0;
            transport.Execute(add ? 5 : 6, /*seq=*/i / 2, add ? "jit_add" : "jit_subtract", in,
                              [&](absl::StatusOr<std::vector<Tensor>> r)
                              {
                                  if (!r.ok()) failures++;
                                  if (--remaining == 0) all_done.Notify();
                              });
        }
        all_done.WaitForNotification();
        EXPECT_EQ(failures.load(), 0);
    }

    TEST(GrpcTransportTest, UnknownDeviceIsNotFound)
    {
        GrpcTransport transport(kGateway);
        std::vector<int32_t> x = {0};
        std::vector<int64_t> dims = {1};
        TensorView in[] = {S32View(x, dims), S32View(x, dims)};
        auto result = RunSync(transport, /*device=*/99, /*seq=*/0, "jit_add", in);
        EXPECT_EQ(result.status().code(), absl::StatusCode::kNotFound);
    }

    TEST(GrpcTransportTest, ModuleNotOnDeviceIsUnimplemented)
    {
        GrpcTransport transport(kGateway);
        std::vector<int32_t> x = {0};
        std::vector<int64_t> dims = {1};
        TensorView in[] = {S32View(x, dims), S32View(x, dims)};
        // jit_add is on device 5, not 6
        auto result = RunSync(transport, /*device=*/6, /*seq=*/0, "jit_add", in);
        EXPECT_EQ(result.status().code(), absl::StatusCode::kUnimplemented);
    }

    TEST(GrpcTransportTest, UnreachableServerIsAnError)
    {
        GrpcTransport transport("localhost:1"); // nothing listens on port 1
        EXPECT_FALSE(transport.ListDevices().ok());

        std::vector<int32_t> x = {0};
        std::vector<int64_t> dims = {1};
        TensorView in[] = {S32View(x, dims), S32View(x, dims)};
        EXPECT_FALSE(RunSync(transport, 5, 0, "jit_add", in).ok());
    }
} //namespace
