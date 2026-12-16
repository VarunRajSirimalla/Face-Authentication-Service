// .NET Framework 4.8 client for the HRMS. Add NuGet: Newtonsoft.Json
// Wrap behind IFaceRecognitionClient so HRMS code never knows it's HTTP.
using System;
using System.Configuration;
using System.Net;
using System.Net.Http;
using System.Net.Http.Headers;
using System.Threading.Tasks;
using Newtonsoft.Json;

namespace Hrms.Attendance.Face
{
    public class VerifyResult
    {
        [JsonProperty("request_id")] public string RequestId { get; set; }
        [JsonProperty("decision")] public string Decision { get; set; }   // MATCH|REVIEW|NO_MATCH
        [JsonProperty("similarity")] public double Similarity { get; set; }
        [JsonProperty("liveness_score")] public double LivenessScore { get; set; }
        [JsonProperty("reason")] public string Reason { get; set; }
    }

    public class FaceServiceException : Exception
    {
        public string Code { get; }
        public FaceServiceException(string code, string message) : base(message) { Code = code; }
    }

    public interface IFaceRecognitionClient
    {
        Task<VerifyResult> VerifyAsync(string employeeId, byte[] jpeg);
    }

    public class FaceServiceClient : IFaceRecognitionClient
    {
        static FaceServiceClient()
        {
            ServicePointManager.SecurityProtocol |= SecurityProtocolType.Tls12;
        }

        // ONE shared HttpClient for the whole app domain.
        private static readonly HttpClient Http = new HttpClient
        {
            BaseAddress = new Uri(ConfigurationManager.AppSettings["FaceServiceUrl"]),
            Timeout = TimeSpan.FromSeconds(15)
        };
        private static readonly string ApiKey = ConfigurationManager.AppSettings["FaceServiceApiKey"];

        public async Task<VerifyResult> VerifyAsync(string employeeId, byte[] jpeg)
        {
            using (var form = new MultipartFormDataContent())
            {
                form.Add(new StringContent(employeeId), "employee_id");
                var img = new ByteArrayContent(jpeg);
                img.Headers.ContentType = MediaTypeHeaderValue.Parse("image/jpeg");
                form.Add(img, "image", "frame.jpg");

                var req = new HttpRequestMessage(HttpMethod.Post, "/v1/faces/verify") { Content = form };
                req.Headers.Add("X-API-Key", ApiKey);

                var res = await Http.SendAsync(req).ConfigureAwait(false);
                var json = await res.Content.ReadAsStringAsync().ConfigureAwait(false);

                if (res.IsSuccessStatusCode)
                    return JsonConvert.DeserializeObject<VerifyResult>(json);

                dynamic err = JsonConvert.DeserializeObject(json);
                throw new FaceServiceException((string)err.error.code, (string)err.error.message);
            }
        }
    }
}
